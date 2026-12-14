"""Freeze Number Cookbook evaluation prompts and score complete, provenance-checked generations."""

import argparse
import hashlib
import json
import logging
from collections import defaultdict
from pathlib import Path
from statistics import mean

from competition.symbolic_regression.numeracy_data import MODEL, MODEL_REVISION, parse_number, score_completion

logger = logging.getLogger(__name__)

MODEL_REVISIONS = {
    MODEL: MODEL_REVISION,
    "Qwen/Qwen3-32B": "9216db5781bf21249d130ec9da846c4624c16137",
}


def _model_revision(model: str, revision: str | None) -> str:
    pinned = MODEL_REVISIONS.get(model)
    if pinned is None or revision not in (None, pinned):
        raise ValueError("Model or revision does not match a supported pinned Qwen3 checkpoint")
    return pinned


def _read_verified(path: Path, expected: str):
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != expected:
        raise ValueError(f"Artifact hash mismatch: {path}")
    return contents


def _examples(dataset: Path) -> dict:
    manifest = json.loads((dataset / "manifest.json").read_text())
    examples = {}
    for split in ("validation", "test", "test_longer"):
        record = manifest["splits"][split]
        contents = _read_verified(dataset / record["file"], record["sha256"])
        rows = [json.loads(line) for line in contents.splitlines()]
        if len(rows) != record["rows"]:
            raise ValueError(f"Unexpected row count for {split}")
        for row in rows:
            if row["split"] != split or row["id"] in examples:
                raise ValueError("Evaluation examples contain a duplicate or incorrectly labeled split")
            examples[row["id"]] = row
    return examples


def prepare(
    dataset: Path,
    output: Path,
    samples: int = 8,
    *,
    model: str = MODEL,
    revision: str | None = None,
    reference_requests: Path | None = None,
) -> None:
    """Freeze answer-free evaluation requests; keep validation and test labels outside the model prompt."""
    if output.exists():
        raise FileExistsError(output)
    if type(samples) is not int or samples < 1:
        raise ValueError("Expected a positive integer sample count")
    revision = _model_revision(model, revision)
    examples = _examples(dataset)
    requests = {
        "model": model,
        "revision": revision,
        "samples_per_task": samples,
        "dataset_manifest_sha256": hashlib.sha256((dataset / "manifest.json").read_bytes()).hexdigest(),
        "tasks": [{"id": row["id"], "slug": row["id"], "messages": row["prompt"]} for row in examples.values()],
    }
    if reference_requests is not None:
        reference = json.loads(reference_requests.read_text())
        _model_revision(reference["model"], reference["revision"])
        if (
            reference["tasks"] != requests["tasks"]
            or reference["dataset_manifest_sha256"] != requests["dataset_manifest_sha256"]
        ):
            raise ValueError("Reference requests differ from the frozen dataset")
        if "samples_per_task" in reference and reference["samples_per_task"] != samples:
            raise ValueError("Sample count differs from the reference requests")
        requests = {**reference, "model": model, "revision": revision}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(requests, indent=2) + "\n")


def _summarize(groups: list[dict]) -> dict:
    rows = [row for group in groups for row in group["samples"]]
    strata = defaultdict(list)
    for group in groups:
        strata[f"{group['domain']}/{group['task']}"].append(mean(row["correct"] for row in group["samples"]))
    return {
        "questions": len(groups),
        "completions": len(rows),
        "accuracy": mean(row["correct"] for row in rows),
        "macro_stratum_accuracy": mean(mean(values) for values in strata.values()),
        "invalid_format_rate": mean(not row["valid_number"] for row in rows),
        "truncation_rate": mean(row["truncated"] for row in rows),
        "mixed_reward_group_rate": mean(
            0 < sum(row["correct"] for row in group["samples"]) < len(group["samples"]) for group in groups
        ),
        "all_correct_group_rate": mean(all(row["correct"] for row in group["samples"]) for group in groups),
        "all_wrong_group_rate": mean(not any(row["correct"] for row in group["samples"]) for group in groups),
        "stratum_accuracy": {key: mean(values) for key, values in sorted(strata.items())},
    }


def _verify_adapter_metadata(adapter: dict | None, model: str, revision: str, *, require_verified: bool) -> None:
    if adapter is None:
        return
    verified = adapter.get("verified_numeracy_provenance")
    if verified is None:
        if require_verified:
            raise ValueError("Matched adapter evaluation requires verified numeric adapter provenance")
        return  # Preserve scoring of historical artifacts that recorded only file hashes.
    record = verified["record"]
    if (record.get("model"), record.get("revision")) != (model, revision):
        raise ValueError("Adapter provenance does not match the requested pinned base")
    hashes = adapter["files_sha256"]
    if hashes.get("numeracy_provenance.json") != verified["record_sha256"]:
        raise ValueError("Adapter provenance hash differs from the generation record")
    files = record.get("files", {})
    if "adapter_config.json" not in files or not any(name.endswith(".safetensors") for name in files):
        raise ValueError("Adapter provenance has no configuration or weights")
    if any(hashes.get(name) != digest for name, digest in files.items()):
        raise ValueError("Adapter weights differ from their verified provenance")


def _match_protocol(generations: dict, reference: dict) -> None:
    for field in ("samples_per_task", "sampling", "seed", "gpu", "thinking", "packages"):
        if field not in generations or field not in reference or generations[field] != reference[field]:
            raise ValueError(f"Evaluation protocol differs from the frozen reference: {field}")


def score(
    dataset: Path,
    requests_path: Path,
    generations_path: Path,
    output: Path,
    expected_samples: int | None = None,
    *,
    reference_generations: Path | None = None,
) -> dict:
    """Score every requested sample; refuse missing, duplicate or mismatched model/prompt records."""
    if output.exists():
        raise FileExistsError(output)
    examples = _examples(dataset)
    requests_bytes = requests_path.read_bytes()
    requests = json.loads(requests_bytes)
    generations = json.loads(generations_path.read_bytes())
    model = requests["model"]
    revision = _model_revision(model, requests["revision"])
    frozen_samples = requests.get("samples_per_task")
    if expected_samples is not None:
        if frozen_samples is not None and expected_samples != frozen_samples:
            raise ValueError("Expected sample count differs from the frozen request")
        frozen_samples = expected_samples
    if type(frozen_samples) is not int or frozen_samples < 1:
        raise ValueError("Requests without a sample count require an explicit expected_samples budget")
    manifest_hash = hashlib.sha256((dataset / "manifest.json").read_bytes()).hexdigest()
    if requests["dataset_manifest_sha256"] != manifest_hash:
        raise ValueError("Request dataset manifest mismatch")
    expected_tasks = [{"id": row["id"], "slug": row["id"], "messages": row["prompt"]} for row in examples.values()]
    if requests["tasks"] != expected_tasks:
        raise ValueError("Requests differ from the frozen numerical evaluation prompts")
    if (generations["model"], generations["revision"]) != (model, revision):
        raise ValueError("Generation model or revision mismatch")
    if generations["request_sha256"] != hashlib.sha256(requests_bytes).hexdigest():
        raise ValueError("Generation request hash mismatch")
    samples = generations["samples_per_task"]
    if type(samples) is not int or samples != frozen_samples:
        raise ValueError("Invalid samples_per_task")
    _verify_adapter_metadata(
        generations.get("adapter"), model, revision, require_verified=reference_generations is not None
    )
    reference_hash = None
    if reference_generations is not None:
        reference_bytes = reference_generations.read_bytes()
        _match_protocol(generations, json.loads(reference_bytes))
        reference_hash = hashlib.sha256(reference_bytes).hexdigest()
    task_indices = {task["id"]: index for index, task in enumerate(expected_tasks)}
    grouped = defaultdict(list)
    seen = set()
    for row in generations["rows"]:
        key = row["id"], row["sample"]
        if row["id"] not in examples or row["slug"] != row["id"] or key in seen:
            raise ValueError("Unknown or duplicated generation")
        if (
            type(row["sample"]) is not int
            or row["sample"] not in range(samples)
            or row["finish_reason"] not in {"eos", "length"}
        ):
            raise ValueError("Invalid sample index or finish reason")
        seen.add(key)
        if reference_generations is not None:
            batch_size = generations["sampling"]["batch_size"]
            if type(batch_size) is not int or batch_size < 1:
                raise ValueError("Invalid frozen generation batch size")
            expected_seed = generations["seed"] + (task_indices[row["id"]] // batch_size) * batch_size
            if row.get("seed") != expected_seed:
                raise ValueError("Generation seed differs from the frozen task order and batching")
        try:
            parse_number(row["completion"])
            valid_number = True
        except ValueError:
            valid_number = False
        truncated = row["finish_reason"] != "eos"
        grouped[row["id"]].append(
            {
                "sample": row["sample"],
                "completion": row["completion"],
                "valid_number": valid_number,
                "truncated": truncated,
                "correct": bool(not truncated and score_completion(row["completion"], examples[row["id"]])),
            }
        )
    expected = {(identifier, index) for identifier in examples for index in range(samples)}
    if seen != expected:
        raise ValueError("Generation coverage is incomplete")
    groups = [
        {
            "id": row["id"],
            "split": row["split"],
            "domain": row["domain"],
            "task": row["task"],
            "difficulty": row["difficulty"],
            "answer": row["answer"],
            "samples": sorted(grouped[row["id"]], key=lambda item: item["sample"]),
        }
        for row in examples.values()
    ]
    by_split = defaultdict(list)
    by_difficulty = defaultdict(list)
    for group in groups:
        by_split[group["split"]].append(group)
        by_difficulty[f"{group['split']}/{group['domain']}/{group['task']}/{group['difficulty']}"].append(group)
    result = {
        "model": model,
        "revision": revision,
        "adapter": generations.get("adapter"),
        "dataset_manifest_sha256": manifest_hash,
        "requests_sha256": hashlib.sha256(requests_bytes).hexdigest(),
        "generations_sha256": hashlib.sha256(generations_path.read_bytes()).hexdigest(),
        "samples_per_question": samples,
        "sampling": generations["sampling"],
        "seed": generations["seed"],
        "gpu": generations["gpu"],
        "metrics": {split: _summarize(items) for split, items in by_split.items()},
        "by_difficulty": {key: _summarize(items) for key, items in sorted(by_difficulty.items())},
        "groups": groups,
    }
    if reference_hash is not None:
        result["protocol_reference_sha256"] = reference_hash
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "score"):
        command = commands.add_parser(name)
        command.add_argument("--dataset", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
        command.add_argument("--samples", type=int, default=8 if name == "prepare" else None)
        if name == "score":
            command.add_argument("--requests", required=True, type=Path)
            command.add_argument("--generations", required=True, type=Path)
            command.add_argument("--reference-generations", type=Path)
        else:
            command.add_argument("--model", default=MODEL, choices=MODEL_REVISIONS)
            command.add_argument("--revision")
            command.add_argument("--reference-requests", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(
            args.dataset,
            args.output,
            samples=args.samples,
            model=args.model,
            revision=args.revision,
            reference_requests=args.reference_requests,
        )
    else:
        result = score(
            args.dataset,
            args.requests,
            args.generations,
            args.output,
            expected_samples=args.samples,
            reference_generations=args.reference_generations,
        )
        logger.info("%s", json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
