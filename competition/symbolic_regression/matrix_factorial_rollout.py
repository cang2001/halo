"""Factorial inference with thinking for a pinned base model or its verified adapter."""

import math
import time
from pathlib import Path

from competition.symbolic_regression.generate_thinking_vllm import completion_row, render_prompts, sampling_arguments
from competition.symbolic_regression.matrix_rollout import MODEL as MODEL
from competition.symbolic_regression.matrix_rollout import REVISION as REVISION
from competition.symbolic_regression.matrix_rollout import (
    SymbolicRolloutEngine,
    validate_model_revision,
    verify_policy,
)


def validate_rollout_request(request: dict) -> None:
    validate_model_revision(request.get("model"), request.get("revision"))
    if request.get("thinking") is not True or request.get("samples") != 8:
        raise ValueError("Rollouts require thinking and eight completions per prompt")
    if request.get("max_new_tokens") != 8192 or request.get("max_prompt_tokens") != 24576:
        raise ValueError("Rollout token limits differ from the factorial protocol")
    tasks = request.get("tasks", [])
    if not tasks or len({task["id"] for task in tasks}) != len(tasks):
        raise ValueError("Rollout tasks must be nonempty and unique")
    if any("answer" in task or not task.get("prompt") for task in tasks):
        raise ValueError("Rollout tasks must contain prompts without answer fields")
    if not isinstance(request.get("seed"), int):
        raise ValueError("Rollouts require an explicit seed")
    if request.get("adapter_path") is None:
        if request.get("adapter_files_sha256") != {}:
            raise ValueError("The original base policy cannot have adapter hashes")
    elif not request.get("adapter_files_sha256"):
        raise ValueError("Adapter rollouts require exact policy hashes")


class FactorialRolloutEngine(SymbolicRolloutEngine):
    """Keep one native engine for all four cells; adapter None means the original model."""

    def generate(self, request: dict) -> dict:
        validate_rollout_request(request)
        self.verify_request_model(request)
        adapter = Path(request["adapter_path"]) if request["adapter_path"] is not None else None
        if adapter is not None:
            verify_policy(adapter, self.model, self.revision, request["adapter_files_sha256"])
        tasks = [{"id": task["id"], "slug": task["id"], "messages": task["prompt"]} for task in request["tasks"]]
        rendered, prompt_ids, closing_id = render_prompts(self.tokenizer, tasks, request["max_new_tokens"])
        if any(len(tokens) > request["max_prompt_tokens"] for tokens in prompt_ids):
            raise ValueError("Full numerical matrix exceeds the prompt cap; truncation is forbidden")
        self.call_index += 1
        lora = (
            self.lora_module.LoRARequest(f"factorial-policy-{self.call_index}", self.call_index, str(adapter))
            if adapter is not None
            else None
        )
        request_ids = {}
        for index, tokens in enumerate(prompt_ids):
            params = self.vllm.SamplingParams(
                **sampling_arguments(8, request["seed"] + index, request["max_new_tokens"], self.eos_ids),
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
                        request["max_new_tokens"],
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
        if adapter is not None:
            verify_policy(adapter, self.model, self.revision, request["adapter_files_sha256"])
        return {
            "model": self.model,
            "revision": self.revision,
            "round": request["round"],
            "policy_step": request["policy_step"],
            "adapter_path": str(adapter) if adapter is not None else None,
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
                "lora_id": self.call_index if adapter is not None else None,
                "lora_dtype": "bfloat16",
                "seed_strategy": "seed_plus_task_index_plus_sample_index",
            },
        }
