"""Versioned symbolic-regression rollouts in the separate, pinned vLLM image."""

import importlib
import importlib.metadata
import json
import math
import time
from pathlib import Path

from competition.symbolic_regression.generate_thinking_vllm import (
    MODEL_REVISIONS,
    completion_row,
    engine_arguments,
    file_sha256,
    render_prompts,
    sampling_arguments,
)

MODEL = "Qwen/Qwen3-32B"
REVISION = MODEL_REVISIONS[MODEL]


def validate_model_revision(model: str, revision: str) -> None:
    if not isinstance(model, str) or not isinstance(revision, str) or MODEL_REVISIONS.get(model) != revision:
        raise ValueError("Rollouts require a supported Qwen3 model and its pinned revision")


def policy_files(adapter: Path) -> dict[str, str]:
    return {
        path.name: file_sha256(path)
        for path in sorted(adapter.iterdir())
        if path.is_file() and path.suffix in {".json", ".safetensors"}
    }


def verify_policy(adapter: Path, model: str, revision: str, expected: dict | None = None) -> dict:
    """Accept the original numeracy adapter or a versioned policy export, with exact hashes."""
    validate_model_revision(model, revision)
    config = json.loads((adapter / "adapter_config.json").read_text())
    if (
        config.get("base_model_name_or_path") != model
        or config.get("revision") not in (None, revision)
        or config.get("peft_type") != "LORA"
        or config.get("r") != 128
    ):
        raise ValueError("Policy adapter does not match the pinned rank-128 model")
    if config.get("modules_to_save") or config.get("use_dora") or config.get("bias", "none") != "none":
        raise ValueError("Unsupported policy adapter extension")
    provenance_path = adapter / "policy_provenance.json"
    if not provenance_path.exists():
        provenance_path = adapter / "numeracy_provenance.json"
    provenance = json.loads(provenance_path.read_text())
    if (provenance.get("model"), provenance.get("revision")) != (model, revision):
        raise ValueError("Policy provenance has a different pinned base")
    covered = provenance.get("files", {})
    weights = {path.name for path in adapter.glob("adapter_model*.safetensors")}
    if not weights or not {"adapter_config.json", *weights} <= covered.keys():
        raise ValueError("Policy provenance does not cover all adapter weights")
    for name, digest in covered.items():
        if Path(name).name != name or file_sha256(adapter / name) != digest:
            raise ValueError("Policy file hash differs from provenance")
    actual = policy_files(adapter)
    if expected is not None and expected != actual:
        raise ValueError("Policy files differ from the requested version")
    return actual


def validate_rollout_request(request: dict) -> None:
    validate_model_revision(request.get("model"), request.get("revision"))
    if request.get("thinking") is not True or request.get("samples") != 8:
        raise ValueError("Rollouts require thinking and eight completions per prompt")
    if request.get("max_new_tokens") != 4096 or request.get("max_prompt_tokens") != 24576:
        raise ValueError("Rollout token limits differ from the pilot protocol")
    tasks = request.get("tasks", [])
    if not tasks or len({task["id"] for task in tasks}) != len(tasks):
        raise ValueError("Rollout tasks must be nonempty and unique")
    if any("answer" in task or not task.get("prompt") for task in tasks):
        raise ValueError("Rollout tasks must contain prompts without answer fields")
    if not isinstance(request.get("seed"), int) or not request.get("adapter_files_sha256"):
        raise ValueError("Rollouts require an explicit seed and exact adapter hashes")


class SymbolicRolloutEngine:
    """Persistent engine; each call serves a distinct, verified adapter identity."""

    def __init__(self, model: str = MODEL, revision: str = REVISION, seed: int = 20261213):
        validate_model_revision(model, revision)
        if importlib.metadata.version("vllm") != "0.32.0":
            raise ValueError("Use the separate vllm-0.32.0 image")
        self.model, self.revision = model, revision
        self.vllm = importlib.import_module("vllm")
        arg_utils = importlib.import_module("vllm.engine.arg_utils")
        self.lora_module = importlib.import_module("vllm.lora.request")
        self.sampling_module = importlib.import_module("vllm.sampling_params")
        transformers = importlib.import_module("transformers")
        self.arguments = engine_arguments(model, revision, seed)
        self.arguments["logprobs_mode"] = "processed_logprobs"
        self.engine = self.vllm.LLMEngine.from_engine_args(arg_utils.EngineArgs(**self.arguments))
        self.tokenizer = self.engine.get_tokenizer()
        config = transformers.GenerationConfig.from_pretrained(model, revision=revision)
        eos = config.eos_token_id
        self.eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
        if self.tokenizer.eos_token_id not in self.eos_ids:
            raise ValueError("Engine tokenizer and pinned model disagree on EOS")
        self.call_index = 0

    def verify_request_model(self, request: dict) -> None:
        if (request["model"], request["revision"]) != (self.model, self.revision):
            raise ValueError("Rollout request differs from the engine's configured model revision")

    def generate(self, request: dict) -> dict:
        validate_rollout_request(request)
        self.verify_request_model(request)
        adapter = Path(request["adapter_path"])
        verify_policy(adapter, self.model, self.revision, request["adapter_files_sha256"])
        tasks = [{"id": task["id"], "slug": task["id"], "messages": task["prompt"]} for task in request["tasks"]]
        rendered, prompt_ids, closing_id = render_prompts(self.tokenizer, tasks, request["max_new_tokens"])
        if any(len(tokens) > request["max_prompt_tokens"] for tokens in prompt_ids):
            raise ValueError("Full numerical matrix exceeds the prompt cap; truncation is forbidden")
        self.call_index += 1
        lora = self.lora_module.LoRARequest(f"matrix-policy-{self.call_index}", self.call_index, str(adapter))
        request_ids = {}
        for index, tokens in enumerate(prompt_ids):
            params = self.vllm.SamplingParams(
                **sampling_arguments(8, request["seed"] + index, 4096, self.eos_ids),
                output_kind=self.sampling_module.RequestOutputKind.FINAL_ONLY,
                logprobs=0,
            )
            request_id = f"matrix-{self.call_index}-{index}"
            request_ids[request_id] = index
            self.engine.add_request(request_id, {"prompt_token_ids": tokens}, params, lora_request=lora)
        started = time.monotonic()
        completed = {}
        while self.engine.has_unfinished_requests():
            for reply in self.engine.step():
                if not reply.finished:
                    continue
                if reply.request_id not in request_ids or reply.request_id in completed:
                    raise ValueError("Duplicate or unknown engine completion")
                index = request_ids[reply.request_id]
                if reply.prompt_token_ids != prompt_ids[index] or sorted(item.index for item in reply.outputs) != list(
                    range(8)
                ):
                    raise ValueError("Engine prompt tokens or sample coverage differ from the request")
                entries = []
                for item in sorted(reply.outputs, key=lambda item: item.index):
                    row = completion_row(
                        self.tokenizer,
                        item,
                        tasks[index],
                        len(prompt_ids[index]),
                        request["seed"] + index,
                        closing_id,
                        self.eos_ids,
                        4096,
                    )
                    if item.logprobs is None or len(item.logprobs) != len(row["token_ids"]):
                        raise ValueError("Missing sampled-token log probabilities")
                    logprobs = [
                        float(scores[token].logprob)
                        for token, scores in zip(row["token_ids"], item.logprobs, strict=True)
                    ]
                    if not all(math.isfinite(value) and value <= 1e-5 for value in logprobs):
                        raise ValueError("Invalid sampled-token log probabilities")
                    entries.append((row, logprobs))
                completed[reply.request_id] = entries
        if len(completed) != len(tasks):
            raise ValueError("Incomplete rollout coverage")
        rows, expanded_prompts, completions, logprobs = [], [], [], []
        for request_id, index in request_ids.items():
            for row, scores in completed[request_id]:
                rows.append(row)
                expanded_prompts.append(prompt_ids[index])
                completions.append(row["token_ids"])
                logprobs.append(scores)
        verify_policy(adapter, self.model, self.revision, request["adapter_files_sha256"])
        return {
            "model": self.model,
            "revision": self.revision,
            "round": request["round"],
            "policy_step": request["policy_step"],
            "adapter_path": str(adapter),
            "adapter_files_sha256": request["adapter_files_sha256"],
            "prompt_ids": expanded_prompts,
            "completion_ids": completions,
            "logprobs": logprobs,
            "rows": rows,
            "rendered_prompts": rendered,
            "thinking_end_token_id": closing_id,
            "eos_token_ids": sorted(self.eos_ids),
            "seconds": time.monotonic() - started,
            "engine": {
                "name": "vllm",
                "version": "0.32.0",
                "arguments": self.arguments,
                "lora_id": self.call_index,
                "lora_dtype": "bfloat16",
                "seed_strategy": "seed_plus_task_index_plus_sample_index",
            },
        }
