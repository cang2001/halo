"""Generate frozen thinking evaluations in Halo's separate vllm-0.32.0 image.

Use vLLM's native Qwen3 loader and optional LoRA kernels; the trainer image and its
Transformers finalization helpers are deliberately not imported into this ABI.
"""

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import logging
import time
from pathlib import Path

logger = logging.getLogger(__name__)

MODEL_REVISIONS = {
    "Qwen/Qwen3-14B": "40c069824f4251a91eefaf281ebe4c544efd3e18",
    "Qwen/Qwen3-32B": "9216db5781bf21249d130ec9da846c4624c16137",
}
ENGINE_CONFIG = {"max_num_seqs": 16}
SEED_STRATEGY = "seed_plus_task_index"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def verify_adapter(adapter: Path, model: str, revision: str) -> dict:
    """Require pinned numeracy provenance and hashes before native LoRA loading."""
    config = json.loads((adapter / "adapter_config.json").read_text())
    provenance_path = adapter / "numeracy_provenance.json"
    provenance = json.loads(provenance_path.read_text())
    if config.get("base_model_name_or_path") != model or config.get("revision") not in (None, revision):
        raise ValueError("Adapter configuration differs from the pinned model")
    if (provenance.get("model"), provenance.get("revision")) != (model, revision):
        raise ValueError("Adapter provenance differs from the pinned model")
    if config.get("r") != 128 or config.get("peft_type") != "LORA":
        raise ValueError("This evaluation requires the selected rank-128 LoRA adapter")
    if config.get("modules_to_save") or config.get("use_dora") or config.get("bias", "none") != "none":
        raise ValueError("Unsupported numeracy adapter extension")
    expected = provenance.get("files", {})
    weights = {path.name for path in adapter.glob("adapter_model*.safetensors")}
    if not weights or not {"adapter_config.json", *weights} <= expected.keys():
        raise ValueError("Adapter provenance does not cover configuration and weights")
    for name, digest in expected.items():
        if Path(name).name != name or file_sha256(adapter / name) != digest:
            raise ValueError(f"Adapter file hash mismatch: {name}")
    hashes = {
        path.name: file_sha256(path)
        for path in sorted(adapter.iterdir())
        if path.is_file() and path.suffix in {".json", ".safetensors"}
    }
    return {
        "path": str(adapter),
        "files_sha256": hashes,
        "verified_numeracy_provenance": {"record": provenance, "record_sha256": hashes[provenance_path.name]},
    }


def validate_requests(requests: dict, model: str, revision: str, samples: int, seed: int, sampling: dict) -> None:
    if MODEL_REVISIONS.get(model) != revision:
        raise ValueError("Use the pinned Qwen3 model revision")
    if (requests.get("model"), requests.get("revision")) != (model, revision):
        raise ValueError("Model differs from frozen requests")
    if requests.get("thinking") is not True or requests.get("engine") != "vllm":
        raise ValueError("Frozen requests must explicitly select vLLM thinking")
    if requests.get("samples_per_task") != samples or samples != 8:
        raise ValueError("Frozen evaluation requires eight samples per task")
    if requests.get("generator_source_sha256") != file_sha256(Path(__file__)):
        raise ValueError("Generator source differs from the frozen request hash")
    protocol = requests.get("protocol", {})
    if protocol.get("sampling") != sampling or protocol.get("seed") != seed:
        raise ValueError("Sampling or seed differs from frozen requests")
    if protocol.get("engine_config") != ENGINE_CONFIG or protocol.get("seed_strategy") != SEED_STRATEGY:
        raise ValueError("Engine configuration or seed strategy differs from frozen requests")
    tasks = requests.get("tasks", [])
    identifiers = [task.get("id") for task in tasks]
    slugs = [task.get("slug") for task in tasks]
    if not tasks or len(set(identifiers)) != len(tasks) or len(set(slugs)) != len(tasks):
        raise ValueError("Requests must contain unique, nonempty tasks")
    if any(not isinstance(value, str) or not value for value in identifiers + slugs):
        raise ValueError("Task IDs and slugs must be nonempty strings")
    if any(not task.get("messages") or "answer" in task for task in tasks):
        raise ValueError("Requests must contain messages without answer fields")


def render_prompts(tokenizer, tasks: list[dict], max_new_tokens: int) -> tuple[list[dict], list[list[int]], int]:
    closing_ids = tokenizer.encode("</think>", add_special_tokens=False)
    if len(closing_ids) != 1 or tokenizer.decode(closing_ids, skip_special_tokens=False) != "</think>":
        raise ValueError("Tokenizer does not represent </think> as one verified token")
    rendered, prompt_ids = [], []
    for task in tasks:
        prompt = tokenizer.apply_chat_template(
            task["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        tokens = tokenizer.encode(prompt, add_special_tokens=False)
        if len(tokens) + max_new_tokens > 32768:
            raise ValueError("Prompt plus completion budget exceeds the frozen context limit")
        rendered.append(
            {
                "id": task["id"],
                "slug": task["slug"],
                "prompt": prompt,
                "input_tokens": len(tokens),
                "messages_sha256": hashlib.sha256(
                    json.dumps(task["messages"], sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
                ).hexdigest(),
            }
        )
        prompt_ids.append(tokens)
    return rendered, prompt_ids, closing_ids[0]


def completion_row(
    tokenizer,
    completion,
    task: dict,
    input_tokens: int,
    seed: int,
    closing_id: int,
    eos_ids: set[int],
    max_new_tokens: int,
) -> dict:
    """Normalize actual sampled tokens; never manufacture an EOS or a final answer."""
    token_ids = list(completion.token_ids)
    if not token_ids or len(token_ids) > max_new_tokens:
        raise ValueError("Engine returned an empty or oversized completion")
    eos_positions = [index for index, token in enumerate(token_ids) if token in eos_ids]
    terminated = bool(eos_positions)
    if terminated and eos_positions != [len(token_ids) - 1]:
        raise ValueError("Engine returned tokens after EOS")
    if completion.finish_reason == "stop":
        if not terminated or completion.stop_reason not in (None, token_ids[-1]):
            raise ValueError("Engine stop was not an actual sampled EOS")
    elif completion.finish_reason == "length":
        if terminated or len(token_ids) != max_new_tokens:
            raise ValueError("Engine length stop disagrees with sampled tokens")
    else:
        raise ValueError("Engine returned an unsuccessful finish reason")
    content_ids = token_ids[:-1] if terminated else token_ids
    closed = closing_id in content_ids
    closing_index = content_ids.index(closing_id) if closed else len(content_ids)
    return {
        "slug": task["slug"],
        "id": task["id"],
        "sample": completion.index,
        "completion": tokenizer.decode(token_ids, skip_special_tokens=True),
        "token_ids": token_ids,
        "finish_reason": "eos" if terminated else "length",
        "completion_tokens": len(token_ids),
        "input_tokens": input_tokens,
        "seed": seed,
        "final_answer": tokenizer.decode(content_ids[closing_index + 1 :], skip_special_tokens=False)
        if closed
        else "",
        "thinking_tokens": closing_index,
        "thinking_closed": closed,
        "engine_finish_reason": completion.finish_reason,
        "engine_stop_reason": completion.stop_reason,
        "engine_sample_seed": seed + completion.index,
    }


def engine_arguments(model: str, revision: str, seed: int) -> dict:
    return {
        "model": model,
        "revision": revision,
        "tokenizer": model,
        "tokenizer_revision": revision,
        "dtype": "bfloat16",
        "tensor_parallel_size": 1,
        "seed": seed,
        "max_model_len": 32768,
        "max_num_seqs": 16,
        "max_num_batched_tokens": 8192,
        "gpu_memory_utilization": 0.9,
        "enable_chunked_prefill": True,
        "enable_prefix_caching": True,
        "enable_lora": True,
        "max_lora_rank": 128,
        "max_loras": 1,
        "max_cpu_loras": 1,
        "lora_dtype": "bfloat16",
        "generation_config": "vllm",
        "trust_remote_code": False,
        "disable_log_stats": False,
    }


def sampling_arguments(samples: int, seed: int, max_new_tokens: int, eos_ids: set[int]) -> dict:
    return {
        "n": samples,
        "seed": seed,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": -1,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "max_tokens": max_new_tokens,
        "min_tokens": 0,
        "ignore_eos": False,
        "stop_token_ids": sorted(eos_ids),
        "stop": None,
        "include_stop_str_in_output": True,
        "skip_special_tokens": False,
    }


def generate(
    request_path: Path,
    output: Path,
    model: str,
    revision: str,
    adapter: Path | None = None,
    samples: int = 8,
    seed: int = 20261212,
    max_new_tokens: int = 8192,
) -> None:
    if output.exists() or output.with_suffix(".partial.json").exists():
        raise FileExistsError("Output or partial results already exist; use a new run directory")
    if max_new_tokens != 8192:
        raise ValueError("Frozen thinking evaluation requires an 8192-token completion cap")
    request_bytes = request_path.read_bytes()
    requests = json.loads(request_bytes)
    sampling = {"do_sample": True, "temperature": 1.0, "top_p": 1.0, "top_k": 0, "max_new_tokens": max_new_tokens}
    validate_requests(requests, model, revision, samples, seed, sampling)
    model_variant = "original" if adapter is None else "sft_adapter"
    if requests.get("model_variant", "sft_adapter") != model_variant:
        raise ValueError("Original versus SFT model selection differs from frozen requests")
    adapter = adapter.resolve() if adapter is not None else None
    adapter_record = verify_adapter(adapter, model, revision) if adapter is not None else None
    version = importlib.metadata.version("vllm")
    if version != "0.32.0":
        raise ValueError("Run this generator in Halo's pinned vllm-0.32.0 image")
    # Optional serving dependencies are loaded only in their separate image.
    vllm = importlib.import_module("vllm")
    arg_utils = importlib.import_module("vllm.engine.arg_utils")
    lora_module = importlib.import_module("vllm.lora.request")
    sampling_module = importlib.import_module("vllm.sampling_params")
    transformers = importlib.import_module("transformers")
    torch = importlib.import_module("torch")
    tokenizer = transformers.AutoTokenizer.from_pretrained(model, revision=revision)
    generation_config = transformers.GenerationConfig.from_pretrained(model, revision=revision)
    eos = generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
    if tokenizer.eos_token_id is None or not eos_ids or tokenizer.eos_token_id not in eos_ids:
        raise ValueError("Pinned generation configuration and tokenizer disagree on EOS")
    if any(not isinstance(token, int) or token < 0 for token in eos_ids):
        raise ValueError("Invalid EOS token IDs")
    rendered, prompt_ids, closing_id = render_prompts(tokenizer, requests["tasks"], max_new_tokens)
    output.parent.mkdir(parents=True, exist_ok=True)
    prompts_path = output.with_suffix(".prompts.json")
    atomic_json(prompts_path, rendered)
    gpu = torch.cuda.get_device_name(0)
    if gpu != requests["protocol"].get("gpu"):
        raise ValueError("GPU differs from the frozen protocol")
    arguments = engine_arguments(model, revision, seed)
    result = {
        "model": model,
        "revision": revision,
        "model_variant": model_variant,
        "request_sha256": hashlib.sha256(request_bytes).hexdigest(),
        "samples_per_task": samples,
        "seed": seed,
        "thinking": True,
        "sampling": sampling,
        "engine": "vllm",
        "engine_config": ENGINE_CONFIG,
        "seed_strategy": SEED_STRATEGY,
        "engine_details": {
            "version": version,
            "arguments": arguments,
            "sampling_top_k": -1,
            "token_ids_include_eos": True,
            "adapter_compute_dtype": "bfloat16" if adapter is not None else None,
            "child_seed_strategy": "task_seed_plus_sample_index",
        },
        "adapter": adapter_record,
        "gpu": gpu,
        "packages": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "vllm")},
        "generator_source_sha256": file_sha256(Path(__file__)),
        "rendered_prompts_sha256": file_sha256(prompts_path),
        "thinking_end_token_id": closing_id,
        "eos_token_ids": sorted(eos_ids),
        "completed": False,
        "rows": [],
    }
    partial_path = output.with_suffix(".partial.json")
    atomic_json(partial_path, result)
    started = time.monotonic()
    engine = vllm.LLMEngine.from_engine_args(arg_utils.EngineArgs(**arguments))
    engine_tokenizer = engine.get_tokenizer()
    engine_rendered, engine_prompt_ids, engine_closing_id = render_prompts(
        engine_tokenizer, requests["tasks"], max_new_tokens
    )
    if (engine_rendered, engine_prompt_ids, engine_closing_id) != (rendered, prompt_ids, closing_id):
        raise ValueError("Engine tokenizer differs from the pinned prompt tokenizer")
    lora = lora_module.LoRARequest("selected-numeracy", 1, str(adapter)) if adapter is not None else None
    for index, tokens in enumerate(prompt_ids):
        params = vllm.SamplingParams(
            **sampling_arguments(samples, seed + index, max_new_tokens, eos_ids),
            output_kind=sampling_module.RequestOutputKind.FINAL_ONLY,
        )
        engine.add_request(str(index), {"prompt_token_ids": tokens}, params, lora_request=lora)
    finished = set()
    last_log = time.monotonic()
    while engine.has_unfinished_requests():
        for reply in engine.step():
            if not reply.finished:
                continue
            index = int(reply.request_id)
            if index in finished or not 0 <= index < len(prompt_ids):
                raise ValueError("Engine returned a duplicate or unknown request")
            if reply.prompt_token_ids != prompt_ids[index] or len(reply.outputs) != samples:
                raise ValueError("Engine returned different prompt tokens or incomplete sample coverage")
            if sorted(completion.index for completion in reply.outputs) != list(range(samples)):
                raise ValueError("Engine returned duplicate or missing sample indices")
            result["rows"].extend(
                completion_row(
                    tokenizer,
                    completion,
                    requests["tasks"][index],
                    len(prompt_ids[index]),
                    seed + index,
                    closing_id,
                    eos_ids,
                    max_new_tokens,
                )
                for completion in sorted(reply.outputs, key=lambda completion: completion.index)
            )
            finished.add(index)
            result["seconds"] = time.monotonic() - started
            atomic_json(partial_path, result)
            logger.info(
                "THINKING_PROGRESS completed=%d total=%d replies=%d seconds=%.1f",
                len(finished),
                len(prompt_ids),
                len(result["rows"]),
                result["seconds"],
            )
        if time.monotonic() - last_log >= 60:
            logger.info(
                "THINKING_PROGRESS completed=%d total=%d seconds=%.1f",
                len(finished),
                len(prompt_ids),
                time.monotonic() - started,
            )
            last_log = time.monotonic()
    if len(finished) != len(prompt_ids):
        raise ValueError("Engine stopped before all requested questions finished")
    if adapter is not None and verify_adapter(adapter, model, revision) != adapter_record:
        raise ValueError("Adapter files changed during evaluation")
    order = {task["id"]: index for index, task in enumerate(requests["tasks"])}
    result["rows"].sort(key=lambda row: (order[row["id"]], row["sample"]))
    result.update(completed=True, seconds=time.monotonic() - started)
    atomic_json(output, result)


def main() -> None:
    logging.basicConfig(level=logging.INFO, force=True)
    logger.addHandler(logging.StreamHandler())
    logger.setLevel(logging.INFO)
    logger.propagate = False
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=MODEL_REVISIONS, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--max-new-tokens", type=int, default=8192)
    parser.add_argument("--batch-size", "--max-num-seqs", dest="max_num_seqs", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--greedy", action="store_true")
    args = parser.parse_args()
    if (args.max_num_seqs, args.temperature, args.top_p, args.top_k) != (16, 1.0, 1.0, 0) or args.greedy:
        parser.error("Frozen vLLM protocol requires max_num_seqs16, temperature1, top_p1, top_k0, sampling")
    generate(
        args.requests,
        args.output,
        args.model,
        args.revision,
        args.adapter,
        args.samples,
        args.seed,
        args.max_new_tokens,
    )


if __name__ == "__main__":
    main()
