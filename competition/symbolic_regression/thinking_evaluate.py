"""Freeze and score the thinking-enabled longer-number multiplication experiment."""

import argparse
import csv
import hashlib
import json
import logging
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from competition.symbolic_regression.numeracy_data import MODEL, parse_number, score_completion
from competition.symbolic_regression.numeracy_evaluate import MODEL_REVISIONS

logger = logging.getLogger(__name__)

SAMPLES = 8
QUESTIONS = 32


def digest(contents: bytes) -> str:
    return hashlib.sha256(contents).hexdigest()


def messages_digest(messages: list[dict]) -> str:
    return digest(json.dumps(messages, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode())


def load_subset(dataset: Path, reference_requests: Path) -> tuple[list[dict], str]:
    manifest_bytes = (dataset / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    examples = []
    for split in ("validation", "test", "test_longer"):
        record = manifest["splits"][split]
        contents = (dataset / record["file"]).read_bytes()
        if digest(contents) != record["sha256"]:
            raise ValueError(f"Frozen dataset hash mismatch: {split}")
        rows = [json.loads(line) for line in contents.splitlines() if line.strip()]
        if len(rows) != record["rows"] or any(row["split"] != split for row in rows):
            raise ValueError(f"Frozen dataset count or split mismatch: {split}")
        examples.extend(rows)
    expected_tasks = [{"id": row["id"], "slug": row["id"], "messages": row["prompt"]} for row in examples]
    reference = json.loads(reference_requests.read_bytes())
    if len(examples) != 512 or len({row["id"] for row in examples}) != 512:
        raise ValueError("Expected all 512 unique frozen evaluation questions")
    if reference["tasks"] != expected_tasks or reference["dataset_manifest_sha256"] != digest(manifest_bytes):
        raise ValueError("Reference request order or messages differ from the frozen dataset")
    if MODEL_REVISIONS.get(reference["model"]) != reference["revision"]:
        raise ValueError("Reference model revision is not pinned")
    if reference.get("samples_per_task", SAMPLES) != SAMPLES:
        raise ValueError("Reference sample count must be eight")
    subset = [row for row in examples if row["split"] == "test_longer" and row["task"] == "multiply_hard"]
    if len(subset) != QUESTIONS:
        raise ValueError("Expected exactly 32 longer-number multiplication questions")
    return subset, digest(manifest_bytes)


def prepare(
    dataset: Path,
    reference_requests: Path,
    generator_source: Path,
    output: Path,
    *,
    model: str = MODEL,
    engine: str = "hf",
    model_variant: str = "sft_adapter",
) -> None:
    """Freeze original answer-free messages, subset order, generation code and protocol."""
    if output.exists():
        raise FileExistsError(output)
    if model not in MODEL_REVISIONS:
        raise ValueError("Unsupported model; choose a pinned Qwen3-14B or Qwen3-32B")
    if engine not in {"hf", "vllm"}:
        raise ValueError("Unsupported thinking engine; choose hf or vllm")
    if model_variant not in {"original", "sft_adapter"} or (model_variant == "original" and engine != "vllm"):
        raise ValueError("Original model baselines require the explicit vLLM profile")
    subset, manifest_hash = load_subset(dataset, reference_requests)
    request = {
        "experiment": "longer-multiplication-thinking-v1",
        "model": model,
        "revision": MODEL_REVISIONS[model],
        "thinking": True,
        "samples_per_task": SAMPLES,
        "dataset_manifest_sha256": manifest_hash,
        "reference_requests_sha256": digest(reference_requests.read_bytes()),
        "generator_source_sha256": digest(generator_source.read_bytes()),
        "protocol": {
            "seed": 20261212,
            "gpu": "NVIDIA H200",
            "sampling": {
                "do_sample": True,
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": 0,
                "max_new_tokens": 8192,
                "batch_size": 2,
            },
        },
        "tasks": [{"id": row["id"], "slug": row["id"], "messages": row["prompt"]} for row in subset],
    }
    if engine == "vllm":
        request["engine"] = "vllm"
        del request["protocol"]["sampling"]["batch_size"]
        request["protocol"]["engine_config"] = {"max_num_seqs": 16}
        request["protocol"]["seed_strategy"] = "seed_plus_task_index"
    if model_variant == "original":
        request["model_variant"] = "original"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(request, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def verify_request(request: dict, dataset: Path, reference_requests: Path) -> list[dict]:
    subset, manifest_hash = load_subset(dataset, reference_requests)
    if MODEL_REVISIONS.get(request["model"]) != request["revision"]:
        raise ValueError("Thinking request model revision is not pinned")
    if (
        request.get("thinking") is not True
        or type(request.get("samples_per_task")) is not int
        or request["samples_per_task"] != SAMPLES
    ):
        raise ValueError("Thinking requests must freeze thinking=true and eight samples")
    if request["dataset_manifest_sha256"] != manifest_hash or request["reference_requests_sha256"] != digest(
        reference_requests.read_bytes()
    ):
        raise ValueError("Thinking request source hash mismatch")
    expected = [{"id": row["id"], "slug": row["id"], "messages": row["prompt"]} for row in subset]
    if request["tasks"] != expected:
        raise ValueError("Thinking requests changed the frozen subset order or messages")
    engine = request.get("engine", "hf")
    if engine not in {"hf", "vllm"}:
        raise ValueError("Unknown thinking request engine")
    if engine == "vllm" and (
        request["protocol"].get("engine_config") != {"max_num_seqs": 16}
        or request["protocol"].get("seed_strategy") != "seed_plus_task_index"
        or "batch_size" in request["protocol"]["sampling"]
    ):
        raise ValueError("vLLM requests must freeze dynamic batching and task-index seeds")
    variant = request.get("model_variant", "sft_adapter")
    if variant not in {"original", "sft_adapter"} or (variant == "original" and engine != "vllm"):
        raise ValueError("Invalid original versus SFT request variant")
    return subset


def verify_rendered_prompts(request: dict, generated: dict, rendered_path: Path) -> dict:
    raw = rendered_path.read_bytes()
    if generated.get("rendered_prompts_sha256") != digest(raw):
        raise ValueError("Rendered prompt sidecar hash mismatch")
    rendered = json.loads(raw)
    if len(rendered) != len(request["tasks"]):
        raise ValueError("Rendered prompt coverage mismatch")
    for task, prompt in zip(request["tasks"], rendered, strict=True):
        if prompt.get("slug") != task["slug"] or prompt.get("id") != task["id"]:
            raise ValueError("Rendered prompt identity or order mismatch")
        if prompt.get("messages_sha256") != messages_digest(task["messages"]):
            raise ValueError("Rendered prompt source messages hash mismatch")
        if not isinstance(prompt.get("prompt"), str) or not prompt["prompt"].endswith("<|im_start|>assistant\n"):
            raise ValueError("Rendered prompt does not end with the native Qwen thinking-mode assistant prefix")
        if type(prompt.get("input_tokens")) is not int or prompt["input_tokens"] < 1:
            raise ValueError("Invalid rendered input token count")
    return {prompt["id"]: prompt["input_tokens"] for prompt in rendered}


def verify_tokens(row: dict, generated: dict) -> None:
    tokens = row["token_ids"]
    if not isinstance(tokens, list) or not tokens or any(type(token) is not int or token < 0 for token in tokens):
        raise ValueError("Invalid generated token IDs")
    if type(row.get("completion_tokens")) is not int or row["completion_tokens"] != len(tokens):
        raise ValueError("Completion token count mismatch")
    eos_ids = generated["eos_token_ids"]
    close_id = generated["thinking_end_token_id"]
    if (
        not isinstance(eos_ids, list)
        or not eos_ids
        or any(type(token) is not int for token in eos_ids)
        or type(close_id) is not int
    ):
        raise ValueError("Missing tokenizer delimiter metadata")
    eos_positions = [index for index, token in enumerate(tokens) if token in eos_ids]
    eos = bool(eos_positions)
    if eos and eos_positions != [len(tokens) - 1]:
        raise ValueError("Tokens continue after an EOS delimiter")
    if row.get("finish_reason") != ("eos" if eos else "length"):
        raise ValueError("Finish reason differs from token IDs")
    if generated.get("engine", "hf") == "vllm":
        if row.get("engine_finish_reason") != ("stop" if eos else "length"):
            raise ValueError("Native vLLM finish reason disagrees with token IDs")
        stop_reason = row.get("engine_stop_reason")
        if stop_reason is not None and (not eos or type(stop_reason) is not int or stop_reason != tokens[-1]):
            raise ValueError("Native vLLM stop reason does not identify the terminal EOS")
    body = tokens[:-1] if eos else tokens
    closed = close_id in body
    thinking_tokens = body.index(close_id) if closed else len(body)
    if type(row.get("thinking_closed")) is not bool or row["thinking_closed"] != closed:
        raise ValueError("Thinking closure differs from token IDs")
    if type(row.get("thinking_tokens")) is not int or row["thinking_tokens"] != thinking_tokens:
        raise ValueError("Thinking token count differs from token IDs")
    if not isinstance(row.get("final_answer"), str) or (not closed and row["final_answer"]):
        raise ValueError("Final answer must be empty when thinking did not close")


def summarize(rows: list[dict]) -> dict:
    lengths = [row["thinking_tokens"] for row in rows]
    return {
        "questions": len({row["id"] for row in rows}),
        "completions": len(rows),
        "correct": sum(row["correct"] for row in rows),
        "accuracy": mean(row["correct"] for row in rows),
        "within_one_percent": sum(row["within_one_percent"] for row in rows),
        "within_one_percent_accuracy": mean(row["within_one_percent"] for row in rows),
        "truncations": sum(row["truncated"] for row in rows),
        "missing_thinking_close": sum(not row["thinking_closed"] for row in rows),
        "invalid_final_answers": sum(not row["valid_final_answer"] for row in rows),
        "thinking_tokens": {
            "mean": mean(lengths),
            "median": median(lengths),
            "min": min(lengths),
            "max": max(lengths),
        },
        "completion_tokens": {
            "mean": mean(row["completion_tokens"] for row in rows),
            "max": max(row["completion_tokens"] for row in rows),
        },
    }


def compare_previous(reference: dict, request: dict, generated: dict, examples: list[dict], rows: list[dict]) -> dict:
    for key in ("model", "revision", "dataset_manifest_sha256"):
        if reference.get(key) != request[key]:
            raise ValueError(f"Previous selected-model score differs: {key}")
    if reference.get("samples_per_question") != SAMPLES:
        raise ValueError("Previous selected-model score must have eight samples")
    for key in ("adapter_config.json", "adapter_model.safetensors"):
        previous_hash = (reference.get("adapter") or {}).get("files_sha256", {}).get(key)
        current_hash = (generated.get("adapter") or {}).get("files_sha256", {}).get(key)
        if not previous_hash or previous_hash != current_hash:
            raise ValueError(f"Previous selected-model adapter differs: {key}")
    groups = reference["groups"]
    if len({group["id"] for group in groups}) != len(groups):
        raise ValueError("Duplicate question in previous selected-model score")
    previous = {group["id"]: group for group in groups}
    current = defaultdict(list)
    for row in rows:
        current[row["id"]].append(row)
    paired = []
    for example in examples:
        group = previous.get(example["id"])
        if group is None or any(group.get(key) != example[key] for key in ("split", "domain", "task", "answer")):
            raise ValueError("Previous selected-model question metadata differs")
        samples = group["samples"]
        if len(samples) != SAMPLES or {sample["sample"] for sample in samples} != set(range(SAMPLES)):
            raise ValueError("Previous selected-model sample coverage differs")
        for sample in samples:
            actual = bool(not sample["truncated"] and score_completion(sample["completion"], example))
            if type(sample["correct"]) is not bool or sample["correct"] != actual:
                raise ValueError("Previous selected-model correctness disagrees with its stored completion")
        paired.append(
            {
                "id": example["id"],
                "domain": example["domain"],
                "before_accuracy": mean(sample["correct"] for sample in samples),
                "after_accuracy": mean(sample["correct"] for sample in current[example["id"]]),
            }
        )
    before_protocol = {
        "engine": reference.get("engine", "hf"),
        "seed_strategy": reference.get("seed_strategy", "seed_plus_batch_start_index"),
        "thinking": False,
        "sampling": reference["sampling"],
        "seed": reference["seed"],
        "gpu": reference["gpu"],
        "questions_in_generation_job": 512,
    }
    after_protocol = {
        "engine": generated.get("engine", "hf"),
        "seed_strategy": generated.get("seed_strategy", "seed_plus_batch_start_index"),
        "engine_config": generated.get("engine_config"),
        "engine_details": generated.get("engine_details"),
        "thinking": True,
        "sampling": generated["sampling"],
        "seed": generated["seed"],
        "gpu": generated["gpu"],
        "questions_in_generation_job": QUESTIONS,
    }
    domains = {
        "all": paired,
        **{
            domain: [row for row in paired if row["domain"] == domain]
            for domain in sorted({row["domain"] for row in paired})
        },
    }
    metrics = {
        domain: {
            "questions": len(items),
            "before_accuracy": mean(row["before_accuracy"] for row in items),
            "after_accuracy": mean(row["after_accuracy"] for row in items),
            "accuracy_delta": mean(row["after_accuracy"] - row["before_accuracy"] for row in items),
        }
        for domain, items in domains.items()
    }
    return {
        "before_protocol": before_protocol,
        "after_protocol": after_protocol,
        "interpretation": "Descriptive paired-question comparison. Thinking, token budget, GPU, batching and generated question subset changed; engine and seed-strategy differences are recorded in the protocols. This is not a pure thinking on/off causal effect. Same numeric messages and selected adapter; no additional training.",
        "metrics": metrics,
        "paired_questions": paired,
    }


def read_evaluation(
    dataset: Path,
    requests: Path,
    reference_requests: Path,
    generations: Path,
    rendered_prompts: Path,
) -> dict:
    """Verify frozen generation artifacts and grade closed, completed numeric answers."""
    request_bytes, generation_bytes = requests.read_bytes(), generations.read_bytes()
    request, generated = json.loads(request_bytes), json.loads(generation_bytes)
    examples = verify_request(request, dataset, reference_requests)
    engine = request.get("engine", "hf")
    if generated.get("engine", "hf") != engine:
        raise ValueError("Generation engine differs from the frozen request")
    variant = request.get("model_variant", "sft_adapter")
    actual_variant = "original" if generated.get("adapter") is None else "sft_adapter"
    if actual_variant != variant or generated.get("model_variant", actual_variant) != variant:
        raise ValueError("Generated model is not the frozen original or SFT variant")
    for field in ("model", "revision", "generator_source_sha256"):
        if generated.get(field) != request[field]:
            raise ValueError(f"Generation provenance mismatch: {field}")
    if generated.get("request_sha256") != digest(request_bytes) or generated.get("thinking") is not True:
        raise ValueError("Generation request hash or thinking mode mismatch")
    if type(generated.get("samples_per_task")) is not int or generated["samples_per_task"] != SAMPLES:
        raise ValueError("Generation sample budget mismatch")
    for field in ("sampling", "seed", "gpu"):
        if generated.get(field) != request["protocol"][field]:
            raise ValueError(f"Generation protocol mismatch: {field}")
    if engine == "vllm":
        for field in ("engine_config", "seed_strategy"):
            if generated.get(field) != request["protocol"][field]:
                raise ValueError(f"Generation vLLM protocol mismatch: {field}")
    input_counts = verify_rendered_prompts(request, generated, rendered_prompts)
    indices = {example["id"]: index for index, example in enumerate(examples)}
    by_id = {example["id"]: example for example in examples}
    seen, rows = set(), []
    for row in generated["rows"]:
        key = (row["id"], row["sample"])
        if (
            row["id"] not in by_id
            or row["slug"] != row["id"]
            or type(row["sample"]) is not int
            or row["sample"] not in range(SAMPLES)
            or key in seen
        ):
            raise ValueError("Unknown, duplicate or malformed thinking sample")
        task_index = indices[row["id"]]
        seed_offset = (
            task_index
            if engine == "vllm"
            else (task_index // generated["sampling"]["batch_size"]) * generated["sampling"]["batch_size"]
        )
        if type(row.get("seed")) is not int or row["seed"] != generated["seed"] + seed_offset:
            raise ValueError("Generation sample seed disagrees with the frozen engine seed strategy")
        if not isinstance(row.get("completion"), str):
            raise ValueError("Raw completion must be preserved as text")
        if row.get("input_tokens") != input_counts[row["id"]]:
            raise ValueError("Sample input token count differs from its rendered prompt")
        if len(row["token_ids"]) > generated["sampling"]["max_new_tokens"]:
            raise ValueError("Completion exceeds the frozen token budget")
        verify_tokens(row, generated)
        seen.add(key)
        expected_number = parse_number(by_id[row["id"]]["answer"])
        try:
            actual_number = parse_number(row["final_answer"])
            valid = True
        except ValueError:
            valid = False
        truncated = row["finish_reason"] != "eos"
        example = by_id[row["id"]]
        completed_number = not truncated and row["thinking_closed"] and valid
        absolute_error = abs(actual_number - expected_number) if valid else None
        within_one_percent = bool(completed_number and absolute_error * 100 <= abs(expected_number))
        relative_error = absolute_error / abs(expected_number) if valid and expected_number else None
        rows.append(
            {
                "id": row["id"],
                "sample": row["sample"],
                "domain": example["domain"],
                "answer": example["answer"],
                "completion": row["completion"],
                "final_answer": row["final_answer"],
                "thinking_closed": row["thinking_closed"],
                "thinking_tokens": row["thinking_tokens"],
                "completion_tokens": row["completion_tokens"],
                "truncated": truncated,
                "valid_final_answer": valid,
                "within_one_percent": within_one_percent,
                "relative_error_fraction": str(relative_error) if relative_error is not None else None,
                "correct": bool(
                    not truncated and row["thinking_closed"] and score_completion(row["final_answer"], example)
                ),
            }
        )
        if engine == "vllm":
            rows[-1].update(
                engine_finish_reason=row["engine_finish_reason"], engine_stop_reason=row.get("engine_stop_reason")
            )
    if seen != {(example["id"], sample) for example in examples for sample in range(SAMPLES)}:
        raise ValueError("Thinking generation coverage is incomplete")
    rows.sort(key=lambda row: (indices[row["id"]], row["sample"]))
    return {
        "request": request,
        "generated": generated,
        "examples": examples,
        "rows": rows,
        "sources": {
            "requests_sha256": digest(request_bytes),
            "generations_sha256": digest(generation_bytes),
            "rendered_prompts_sha256": digest(rendered_prompts.read_bytes()),
            "generator_source_sha256": request["generator_source_sha256"],
            "reference_requests_sha256": request["reference_requests_sha256"],
            "dataset_manifest_sha256": request["dataset_manifest_sha256"],
        },
    }


def build_summary(evaluation: dict) -> dict:
    request, generated, rows = evaluation["request"], evaluation["generated"], evaluation["rows"]
    return {
        "experiment": request["experiment"],
        "model": request["model"],
        "revision": request["revision"],
        "model_variant": request.get("model_variant", "sft_adapter"),
        "samples_per_question": SAMPLES,
        "thinking": True,
        "engine": generated.get("engine", "hf"),
        "seed_strategy": generated.get("seed_strategy", "seed_plus_batch_start_index"),
        "engine_config": generated.get("engine_config"),
        "engine_details": generated.get("engine_details"),
        "metrics": summarize(rows),
        "by_domain": {
            domain: summarize([row for row in rows if row["domain"] == domain])
            for domain in sorted({row["domain"] for row in rows})
        },
        "sampling": generated["sampling"],
        "seed": generated["seed"],
        "gpu": generated["gpu"],
        "adapter": generated.get("adapter"),
        "sources": evaluation["sources"].copy(),
        "relative_error_definition": "abs(prediction-target)/abs(target) <= 1/100, using exact rational arithmetic; requires EOS and closed thinking. A zero target requires an exact zero answer.",
    }


def score(
    dataset: Path,
    requests: Path,
    reference_requests: Path,
    generations: Path,
    rendered_prompts: Path,
    reference_score: Path,
    output: Path,
    *,
    reference_generations: Path | None = None,
) -> dict:
    """Write the selected-SFT thinking-on versus historical thinking-off report."""
    if output.exists():
        raise FileExistsError(output)
    evaluated = read_evaluation(dataset, requests, reference_requests, generations, rendered_prompts)
    request, generated, examples, rows = (evaluated[key] for key in ("request", "generated", "examples", "rows"))
    if request.get("model_variant", "sft_adapter") != "sft_adapter":
        raise ValueError("Use score-original to compare original thinking-on with SFT thinking-on")
    reference = json.loads(reference_score.read_bytes())
    reference_generations = reference_generations or reference_score.parent / "sft-evaluation" / "generations.json"
    previous_bytes = reference_generations.read_bytes()
    previous = json.loads(previous_bytes)
    if reference.get("generations_sha256") != digest(previous_bytes) or previous.get("thinking") is not False:
        raise ValueError("Previous score does not verify a no-thinking generation artifact")
    for field in ("model", "revision", "sampling", "seed", "gpu"):
        if previous.get(field) != reference.get(field):
            raise ValueError(f"Previous score protocol disagrees with its generation artifact: {field}")
    reference["engine"] = previous.get("engine", "hf")
    reference["seed_strategy"] = previous.get("seed_strategy", "seed_plus_batch_start_index")
    comparison = compare_previous(reference, request, generated, examples, rows)
    summary = build_summary(evaluated)
    summary["sources"]["reference_score_sha256"] = digest(reference_score.read_bytes())
    output.mkdir(parents=True)
    for name, payload in (
        ("summary.json", summary),
        ("comparison.json", comparison),
        ("answers.json", {"rows": rows}),
    ):
        (output / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    with (output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["domain", "questions", "before_accuracy", "after_accuracy", "accuracy_delta"]
        )
        writer.writeheader()
        writer.writerows({"domain": domain, **metric} for domain, metric in comparison["metrics"].items())
    return summary


def compare_thinking(original: dict, sft: dict) -> dict:
    """Compare original and SFT outputs only when prompts and inference settings match."""
    if (
        original["request"].get("model_variant") != "original"
        or sft["request"].get("model_variant", "sft_adapter") != "sft_adapter"
    ):
        raise ValueError("Matched thinking comparison requires original then SFT variants")
    for key in ("model", "revision", "dataset_manifest_sha256", "tasks"):
        if original["request"][key] != sft["request"][key]:
            raise ValueError(f"Original and SFT frozen requests differ: {key}")
    for key in (
        "engine",
        "samples_per_task",
        "thinking",
        "sampling",
        "seed",
        "gpu",
        "engine_config",
        "seed_strategy",
        "packages",
    ):
        if original["generated"].get(key) != sft["generated"].get(key):
            raise ValueError(f"Original and SFT inference protocols differ: {key}")
    for key in ("version", "arguments", "sampling_top_k", "token_ids_include_eos", "child_seed_strategy"):
        if (
            key not in original["generated"]["engine_details"]
            or key not in sft["generated"]["engine_details"]
            or original["generated"]["engine_details"][key] != sft["generated"]["engine_details"][key]
        ):
            raise ValueError(f"Original and SFT serving engine settings differ: {key}")
    if original["sources"]["rendered_prompts_sha256"] != sft["sources"]["rendered_prompts_sha256"]:
        raise ValueError("Original and SFT rendered prompts differ")
    original_rows, sft_rows = original["rows"], sft["rows"]
    domains = ["all", *sorted({row["domain"] for row in original_rows})]
    metrics = {}
    for domain in domains:
        before = summarize([row for row in original_rows if domain == "all" or row["domain"] == domain])
        after = summarize([row for row in sft_rows if domain == "all" or row["domain"] == domain])
        metrics[domain] = {
            "questions": before["questions"],
            "completions_per_model": before["completions"],
            "original_accuracy": before["accuracy"],
            "sft_accuracy": after["accuracy"],
            "accuracy_delta_sft_minus_original": after["accuracy"] - before["accuracy"],
            "original_within_one_percent_accuracy": before["within_one_percent_accuracy"],
            "sft_within_one_percent_accuracy": after["within_one_percent_accuracy"],
            "within_one_percent_delta_sft_minus_original": after["within_one_percent_accuracy"]
            - before["within_one_percent_accuracy"],
            "original_truncations": before["truncations"],
            "sft_truncations": after["truncations"],
        }
    paired = []
    for example in original["examples"]:
        before = [row for row in original_rows if row["id"] == example["id"]]
        after = [row for row in sft_rows if row["id"] == example["id"]]
        paired.append(
            {
                "id": example["id"],
                "domain": example["domain"],
                "original_correct": sum(row["correct"] for row in before),
                "sft_correct": sum(row["correct"] for row in after),
                "original_within_one_percent": sum(row["within_one_percent"] for row in before),
                "sft_within_one_percent": sum(row["within_one_percent"] for row in after),
            }
        )
    return {
        "model": original["request"]["model"],
        "revision": original["request"]["revision"],
        "comparison": "original thinking-on versus selected-SFT thinking-on",
        "metrics": metrics,
        "paired_questions": paired,
        "original_sources": original["sources"],
        "sft_sources": sft["sources"],
        "protocol": original["request"]["protocol"],
        "engine": original["generated"]["engine"],
        "original_adapter": None,
        "sft_adapter": sft["generated"]["adapter"],
        "interpretation": "Both models use identical frozen prompts, thinking on, sampling, task seeds, engine settings and hardware. The selected SFT adapter is applied only to the SFT model. Generator source hashes differ because the original-model run adds optional-adapter support; the prior generator is archived. Eight responses per question are repeated attempts, not independent questions. One training seed and one inference seed are represented.",
    }


def score_original(
    dataset: Path,
    requests: Path,
    reference_requests: Path,
    generations: Path,
    rendered_prompts: Path,
    sft_requests: Path,
    sft_generations: Path,
    sft_rendered_prompts: Path,
    output: Path,
) -> dict:
    """Create an immutable original-versus-SFT report with thinking on for both."""
    if output.exists():
        raise FileExistsError(output)
    original = read_evaluation(dataset, requests, reference_requests, generations, rendered_prompts)
    sft = read_evaluation(dataset, sft_requests, reference_requests, sft_generations, sft_rendered_prompts)
    comparison = compare_thinking(original, sft)
    summary, sft_summary = build_summary(original), build_summary(sft)
    output.mkdir(parents=True)
    for name, payload in (
        ("summary.json", summary),
        ("sft-summary-regraded.json", sft_summary),
        ("comparison.json", comparison),
        ("answers.json", {"rows": original["rows"]}),
    ):
        (output / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    with (output / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["domain", *comparison["metrics"]["all"]])
        writer.writeheader()
        writer.writerows({"domain": domain, **metric} for domain, metric in comparison["metrics"].items())
    with (output / "paired-questions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparison["paired_questions"][0]))
        writer.writeheader()
        writer.writerows(comparison["paired_questions"])
    (output / "complete.json").write_text(
        json.dumps(
            {
                "complete": True,
                "original_generations_sha256": original["sources"]["generations_sha256"],
                "sft_generations_sha256": sft["sources"]["generations_sha256"],
            }
        )
        + "\n"
    )
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "score", "score-original"):
        command = commands.add_parser(name)
        command.add_argument("--dataset", required=True, type=Path)
        command.add_argument("--reference-requests", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
        if name == "prepare":
            command.add_argument("--generator-source", required=True, type=Path)
            command.add_argument("--model", choices=MODEL_REVISIONS, default=MODEL)
            command.add_argument("--engine", choices=("hf", "vllm"), default="hf")
            command.add_argument("--model-variant", choices=("original", "sft_adapter"), default="sft_adapter")
        else:
            for argument in ("requests", "generations", "rendered-prompts"):
                command.add_argument(f"--{argument}", required=True, type=Path)
            if name == "score":
                command.add_argument("--reference-score", required=True, type=Path)
                command.add_argument("--reference-generations", type=Path)
            else:
                for argument in ("sft-requests", "sft-generations", "sft-rendered-prompts"):
                    command.add_argument(f"--{argument}", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(
            args.dataset,
            args.reference_requests,
            args.generator_source,
            args.output,
            model=args.model,
            engine=args.engine,
            model_variant=args.model_variant,
        )
        logger.info("Frozen %d questions × %d samples; gold answers remain local", QUESTIONS, SAMPLES)
    elif args.command == "score":
        summary = score(
            args.dataset,
            args.requests,
            args.reference_requests,
            args.generations,
            args.rendered_prompts,
            args.reference_score,
            args.output,
            reference_generations=args.reference_generations,
        )
        logger.info(
            "%s",
            json.dumps({"model": summary["model"], "metrics": summary["metrics"], "by_domain": summary["by_domain"]}),
        )
    else:
        summary = score_original(
            args.dataset,
            args.requests,
            args.reference_requests,
            args.generations,
            args.rendered_prompts,
            args.sft_requests,
            args.sft_generations,
            args.sft_rendered_prompts,
            args.output,
        )
        logger.info(
            "%s",
            json.dumps({"model": summary["model"], "metrics": summary["metrics"], "by_domain": summary["by_domain"]}),
        )


if __name__ == "__main__":
    main()
