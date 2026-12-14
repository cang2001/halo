"""Generate batched replies from a pinned Qwen checkpoint, optionally with a saved adapter."""

import argparse
import hashlib
import importlib.metadata
import json
import logging
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model

logger = logging.getLogger(__name__)


def thinking_end_token(tokenizer) -> int:
    """Verify the tokenizer represents Qwen's reasoning terminator as one token."""
    token_ids = tokenizer.encode("</think>", add_special_tokens=False)
    if len(token_ids) != 1 or tokenizer.decode(token_ids, skip_special_tokens=False) != "</think>":
        raise ValueError("Thinking mode requires a tokenizer with a single </think> token")
    return token_ids[0]


def split_thinking(tokenizer, token_ids: list[int], end_token_id: int, eos_ids: set[int]) -> dict:
    """Separate the final answer without treating incomplete reasoning as an answer.

    Input tokens have already been trimmed through the first EOS. The reasoning
    token count excludes the closing marker and terminal EOS; with no closing
    marker, every generated non-EOS token belongs to incomplete reasoning.
    """
    content_ids = token_ids[:-1] if token_ids and token_ids[-1] in eos_ids else token_ids
    if end_token_id not in content_ids:
        return {"final_answer": "", "thinking_tokens": len(content_ids), "thinking_closed": False}
    closing_index = content_ids.index(end_token_id)
    return {
        "final_answer": tokenizer.decode(content_ids[closing_index + 1 :], skip_special_tokens=False),
        "thinking_tokens": closing_index,
        "thinking_closed": True,
    }


def generate(
    request_path: Path,
    output: Path,
    model_name: str,
    revision: str,
    samples: int,
    seed: int,
    *,
    adapter: Path | None = None,
    batch_size: int = 1,
    max_new_tokens: int = 256,
    greedy: bool = False,
    temperature: float = 0.7,
    top_p: float = 0.8,
    top_k: int = 20,
    thinking: bool = False,
) -> None:
    """Save all sampled replies and exact rendered prompts; refuse truncated inputs."""
    if output.exists():
        raise FileExistsError(output)
    if min(samples, batch_size, max_new_tokens) < 1 or (greedy and samples != 1):
        raise ValueError("Positive batch/sample/token counts required; greedy decoding requires one sample")
    if temperature <= 0 or not 0 < top_p <= 1 or top_k < 0:
        raise ValueError("Invalid sampling temperature, top_p or top_k")
    request_bytes = request_path.read_bytes()
    requests = json.loads(request_bytes)
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    end_token_id = thinking_end_token(tokenizer) if thinking else None
    rendered = []
    for task in requests["tasks"]:
        prompt = tokenizer.apply_chat_template(
            task["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=thinking
        )
        count = len(tokenizer.encode(prompt, add_special_tokens=False))
        if count + max_new_tokens > 32768:
            raise ValueError(f"Task {task['slug']} exceeds the native context window: {count} input tokens")
        rendered.append({"slug": task["slug"], "prompt": prompt, "input_tokens": count})
        if thinking:
            rendered[-1].update(
                id=task["id"],
                messages_sha256=hashlib.sha256(
                    json.dumps(task["messages"], sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
                ).hexdigest(),
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".prompts.json").write_text(json.dumps(rendered, indent=2) + "\n")
    started = time.monotonic()
    configure_float32_matmul_precision()
    model = AutoModelForCausalLM.from_pretrained(
        model_name, revision=revision, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
    )
    adapter_provenance = None
    if adapter is not None:
        adapter = adapter.resolve()
        config = json.loads((adapter / "adapter_config.json").read_text())
        if config.get("base_model_name_or_path") != model_name:
            raise ValueError("Adapter base model does not match the requested model")
        if config.get("revision") not in (None, revision):
            raise ValueError("Adapter base revision does not match the requested revision")
        hashes = {}
        for path in sorted(adapter.glob("*")):
            if path.is_file() and path.suffix in {".safetensors", ".json"}:
                digest = hashlib.sha256()
                with path.open("rb") as source:
                    for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
                        digest.update(chunk)
                hashes[path.name] = digest.hexdigest()
        if not any(name.endswith(".safetensors") for name in hashes):
            raise ValueError("Adapter has no safetensors weights")
        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
        adapter_provenance = {"path": str(adapter), "files_sha256": hashes}
    finalize_loaded_model(model)
    model.eval()
    result = {
        "model": model_name,
        "revision": revision,
        "request_sha256": hashlib.sha256(request_bytes).hexdigest(),
        "samples_per_task": samples,
        "seed": seed,
        "thinking": thinking,
        "sampling": {
            "do_sample": not greedy,
            "temperature": None if greedy else temperature,
            "top_p": None if greedy else top_p,
            "top_k": None if greedy else top_k,
            "max_new_tokens": max_new_tokens,
            "batch_size": batch_size,
        },
        "adapter": adapter_provenance,
        "gpu": torch.cuda.get_device_name(0),
        "packages": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "halo")},
        "rows": [],
    }
    if thinking:
        result.update(
            generator_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            rendered_prompts_sha256=hashlib.sha256(output.with_suffix(".prompts.json").read_bytes()).hexdigest(),
            thinking_end_token_id=end_token_id,
        )
    for index in range(0, len(rendered), batch_size):
        batch = requests["tasks"][index : index + batch_size]
        prompt_batch = rendered[index : index + batch_size]
        torch.manual_seed(seed + index)
        inputs = tokenizer(
            [item["prompt"] for item in prompt_batch], add_special_tokens=False, padding=True, return_tensors="pt"
        ).to("cuda")
        task_started = time.monotonic()
        sampling = {} if greedy else {"temperature": temperature, "top_p": top_p, "top_k": top_k}
        with torch.inference_mode():
            sampled = model.generate(
                **inputs,
                do_sample=not greedy,
                num_return_sequences=samples,
                **sampling,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
            )
        eos_ids = model.generation_config.eos_token_id
        eos_ids = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids or [tokenizer.eos_token_id])
        if thinking:
            result["eos_token_ids"] = sorted(eos_ids)
        for row_index, tokens in enumerate(sampled[:, inputs["input_ids"].shape[1] :]):
            task_index, sample_index = divmod(row_index, samples)
            task, prompt_info = batch[task_index], prompt_batch[task_index]
            token_ids = tokens.tolist()
            eos_positions = [i for i, token in enumerate(token_ids) if token in eos_ids]
            terminated = bool(eos_positions)
            if terminated:
                token_ids = token_ids[: eos_positions[0] + 1]
            result["rows"].append(
                {
                    "slug": task["slug"],
                    "id": task["id"],
                    "sample": sample_index,
                    "completion": tokenizer.decode(token_ids, skip_special_tokens=True),
                    "token_ids": token_ids,
                    "finish_reason": "eos" if terminated else "length",
                    "completion_tokens": len(token_ids),
                    "input_tokens": prompt_info["input_tokens"],
                    "seed": seed + index,
                }
            )
            if thinking:
                result["rows"][-1].update(split_thinking(tokenizer, token_ids, end_token_id, eos_ids))
        result["seconds"] = time.monotonic() - started
        temporary = output.with_suffix(".partial.json")
        temporary.write_text(json.dumps(result, indent=2) + "\n")
        logger.info(
            "%s",
            json.dumps(
                {
                    "first_task": batch[0]["slug"],
                    "tasks": len(batch),
                    "seconds": time.monotonic() - task_started,
                    "replies": len(batch) * samples,
                }
            ),
        )
    result["peak_gpu_memory_bytes"] = torch.cuda.max_memory_allocated()
    output.write_text(json.dumps(result, indent=2) + "\n")


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-14B")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--thinking", action="store_true", help="Enable Qwen reasoning and extract the final answer")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("samples must be positive")
    generate(
        args.requests,
        args.output,
        args.model,
        args.revision,
        args.samples,
        args.seed,
        adapter=args.adapter,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        greedy=args.greedy,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        thinking=args.thinking,
    )


if __name__ == "__main__":
    main()
