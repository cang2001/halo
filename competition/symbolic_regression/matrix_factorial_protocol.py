"""Freeze disjoint checkpoint and final task sets for pinned matrix experiments."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from competition.symbolic_regression import matrix_tasks
from competition.symbolic_regression.generate_thinking_vllm import MODEL_REVISIONS

SCHEMA = "matrix-factorial-protocol-v1"
CELLS = {
    "original": {"sft": False, "grpo": False, "label": "Original"},
    "cookbook_sft": {"sft": True, "grpo": False, "label": "Cookbook SFT"},
    "grpo_only": {"sft": False, "grpo": True, "label": "GRPO only"},
    "sft_grpo": {"sft": True, "grpo": True, "label": "SFT + GRPO"},
}
STAGES = {
    "train": "train.jsonl",
    "preflight": "preflight.jsonl",
    "checkpoint": "checkpoint_validation.jsonl",
    "final": "final_evaluation.jsonl",
}
SYSTEM_ADDENDUM = (
    "Propose one compact candidate even if uncertain. Keep reasoning brief. "
    "Do not calculate or optimize numeric coefficients by hand; use c0 through c5 "
    "and let the external fitter estimate them. Finish with the required JSON."
)
MODEL = "Qwen/Qwen3-32B"
REVISION = MODEL_REVISIONS[MODEL]


def _rank(identifier: str) -> str:
    return hashlib.sha256(identifier.encode()).hexdigest()


def select_task_ids(manifest: dict) -> dict[str, list[str]]:
    """Choose by opaque ID hashes only; source families are used only for balancing."""
    excluded = set(manifest["pilot_task_ids"])
    audit = manifest["source_audit_not_for_prompts"]
    seen = sorted(
        {audit[entry["id"]]["family"] for entry in manifest["tasks"] if entry["task_partition"] == "validation"}
    )
    held = sorted(
        {audit[entry["id"]]["family"] for entry in manifest["tasks"] if entry["task_partition"] == "held_out"}
    )
    if len(seen) != 6 or len(held) != 3 or set(seen) & set(held):
        raise ValueError("The factorial protocol requires six seen and three disjoint held-out families")
    checkpoint, final = [], []
    for partition, families in (("validation", seen), ("held_out", held)):
        for family in families:
            identifiers = sorted(
                (
                    entry["id"]
                    for entry in manifest["tasks"]
                    if entry["task_partition"] == partition
                    and entry["id"] not in excluded
                    and audit[entry["id"]]["family"] == family
                ),
                key=_rank,
            )
            if len(identifiers) < 2:
                raise ValueError(f"Insufficient unexposed tasks for {partition}/{family}")
            if partition == "validation":
                checkpoint.append(identifiers[0])
                final.append(identifiers[1])
            else:
                final.extend(identifiers[:2])
    if set(checkpoint) & set(final) or (set(checkpoint) | set(final)) & excluded:
        raise ValueError("Task role isolation failed")
    train = [entry["id"] for entry in manifest["tasks"] if entry["task_partition"] == "train"]
    representatives = [
        min((identifier for identifier in train if audit[identifier]["family"] == family), key=_rank)
        for family in seen
    ]
    preflight = sorted(representatives, key=_rank)[:2]
    return {"train": train, "preflight": preflight, "checkpoint": checkpoint, "final": final}


def transform_prompt(prompt: list[dict]) -> list[dict]:
    if [message.get("role") for message in prompt] != ["system", "user"]:
        raise ValueError("Expected one generic system instruction and one full numeric matrix")
    return [{"role": "system", "content": prompt[0]["content"] + " " + SYSTEM_ADDENDUM}, dict(prompt[1])]


def selected_cells(training_cells) -> dict:
    """Return the complete factorial design or the sequential SFT-to-GRPO design."""
    if not isinstance(training_cells, (tuple, list)) or tuple(training_cells) not in (
        ("grpo_only", "sft_grpo"), ("sft_grpo",),
    ):
        raise ValueError("Training cells must be grpo_only,sft_grpo or only sft_grpo")
    names = ("original", "cookbook_sft", *training_cells)
    return {name: CELLS[name] for name in names}


def prepare_protocol(
    dataset_root: Path,
    output: Path,
    *,
    model: str = MODEL,
    revision: str | None = None,
    training_cells=("grpo_only", "sft_grpo"),
) -> dict:
    if model not in MODEL_REVISIONS:
        raise ValueError("Protocol requires a supported pinned model")
    revision = MODEL_REVISIONS[model] if revision is None else revision
    if revision != MODEL_REVISIONS[model]:
        raise ValueError("Protocol requires the frozen revision of the selected model")
    cells = selected_cells(training_cells)
    dataset_root, output = Path(dataset_root).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    dataset = matrix_tasks.load_manifest(dataset_root)
    identifiers = select_task_ids(dataset)
    rows = {
        row["id"]: {**row, "prompt": transform_prompt(row["prompt"])}
        for partition in ("train", "validation", "held_out")
        for row in matrix_tasks.load_rows(dataset_root, partition)
    }
    output.mkdir(parents=True)
    splits = {}
    for stage, filename in STAGES.items():
        selected = [rows[identifier] for identifier in identifiers[stage]]
        path = output / filename
        path.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in selected))
        splits[stage] = {
            "file": filename,
            "sha256": matrix_tasks.file_sha256(path),
            "rows": len(selected),
            "task_ids": identifiers[stage],
        }
    result = {
        "schema": SCHEMA,
        "dataset_root": str(dataset_root),
        "dataset_manifest_sha256": matrix_tasks.file_sha256(dataset_root / "manifest.json"),
        "model": model,
        "revision": revision,
        "cells": cells,
        "splits": splits,
        "excluded_exploratory_task_ids": dataset["pilot_task_ids"],
        "system_addendum": SYSTEM_ADDENDUM,
        "system_addendum_sha256": hashlib.sha256(SYSTEM_ADDENDUM.encode()).hexdigest(),
        "selection_rule": "Per family, sort nonexploratory task IDs by SHA256(id). Seen: first checkpoint, second final. Held-out: first two final.",
        "family_audit_not_for_prompts": {
            identifier: dataset["source_audit_not_for_prompts"][identifier]["family"]
            for stage in identifiers.values()
            for identifier in stage
        },
        "protocol": {
            "samples_per_task": 8,
            "thinking": True,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": 0,
            "max_new_tokens": 8192,
            "max_prompt_tokens": 24576,
            "seed": 20261214,
            "seed_strategy": "seed_plus_task_index_plus_sample_index",
            "stage_seeds": {"preflight": 20461214, "checkpoint": 20311214, "final": 20361214},
            "visible_fitting_rows": 144,
            "candidate_ranking_rows": 48,
            "final_test_rows": 48,
            "candidate_selection": "Maximum valid-row continuous reward among valid formulas; sample-index tie break",
            "checkpoint_selection_metric": "mean_all8_valid_reward",
            "checkpoint_tie_break": "earliest optimizer step",
            "coverage_rule": "abs(error)<=0.01*max(abs(y),0.001*RMS(y_fit),1e-12)",
            "checkpoint_role": "Only six checkpoint tasks; score valid rows, never test rows",
            "final_role": "Run each cell only after checkpoint selection is fixed; final results never select checkpoints",
        },
    }
    matrix_tasks.write_json(output / "manifest.json", result)
    return result


def load_protocol(dataset_root: Path, protocol_root: Path) -> dict:
    dataset_root, protocol_root = Path(dataset_root), Path(protocol_root)
    manifest = json.loads((protocol_root / "manifest.json").read_text())
    if manifest.get("schema") != SCHEMA:
        raise ValueError("Unsupported factorial protocol schema")
    if manifest["dataset_manifest_sha256"] != matrix_tasks.file_sha256(dataset_root / "manifest.json"):
        raise ValueError("Factorial protocol refers to a different frozen matrix dataset")
    dataset = matrix_tasks.load_manifest(dataset_root)
    expected = select_task_ids(dataset)
    if manifest.get("excluded_exploratory_task_ids") != dataset["pilot_task_ids"]:
        raise ValueError("Exploratory task exclusions differ from the frozen dataset")
    cells = manifest.get("cells", {})
    training_cells = tuple(name for name in CELLS if name in cells and CELLS[name]["grpo"])
    model, revision = manifest.get("model"), manifest.get("revision")
    if (
        cells != selected_cells(training_cells)
        or any(type(values.get(key)) is not bool for values in cells.values() for key in ("sft", "grpo"))
        or model not in MODEL_REVISIONS
        or revision != MODEL_REVISIONS[model]
    ):
        raise ValueError("Factorial cell or pinned-model contract changed")
    if (
        manifest.get("system_addendum") != SYSTEM_ADDENDUM
        or manifest.get("system_addendum_sha256") != hashlib.sha256(SYSTEM_ADDENDUM.encode()).hexdigest()
    ):
        raise ValueError("Factorial generic prompt addendum changed")
    if manifest["protocol"]["max_new_tokens"] != 8192 or manifest["protocol"]["samples_per_task"] != 8:
        raise ValueError("Factorial decoding protocol changed")
    for stage, filename in STAGES.items():
        record = manifest["splits"][stage]
        if (
            record["file"] != filename
            or record["task_ids"] != expected[stage]
            or record["rows"] != len(expected[stage])
        ):
            raise ValueError("Factorial role allocation differs from its deterministic specification")
        if matrix_tasks.file_sha256(protocol_root / filename) != record["sha256"]:
            raise ValueError("Factorial JSONL hash mismatch")
    return manifest


def load_protocol_rows(dataset_root: Path, protocol_root: Path, stage: str = "checkpoint") -> list[dict]:
    if stage not in STAGES:
        raise ValueError("Unknown factorial stage")
    protocol = load_protocol(dataset_root, protocol_root)
    record = protocol["splits"][stage]
    rows = [json.loads(line) for line in (Path(protocol_root) / record["file"]).read_text().splitlines()]
    if [row["id"] for row in rows] != record["task_ids"]:
        raise ValueError("Factorial rows differ from the frozen role order")
    dataset = matrix_tasks.load_manifest(dataset_root)
    entries = {entry["id"]: entry for entry in dataset["tasks"]}
    for row in rows:
        task = matrix_tasks.load_matrix_task(dataset_root, row["id"], manifest=dataset)
        if row["task_id"] != row["id"] or row["task_path"] != entries[row["id"]]["path"]:
            raise ValueError("Factorial row identity or path differs from its numeric task")
        if row["task_partition"] != task["metadata"]["task_partition"]:
            raise ValueError("Factorial task partition differs from its frozen numeric task")
        if row["prompt"] != transform_prompt(matrix_tasks.build_messages(task)):
            raise ValueError("Factorial prompt differs from its full anonymous fitting matrix")
    expected_counts = (
        {"train": sum(entry["task_partition"] == "train" for entry in dataset["tasks"])}
        if stage == "train"
        else (
            {"train": 2}
            if stage == "preflight"
            else ({"validation": 6} if stage == "checkpoint" else {"validation": 6, "held_out": 6})
        )
    )
    if Counter(row["task_partition"] for row in rows) != expected_counts:
        raise ValueError("Factorial role counts differ from six checkpoint or twelve final tasks")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=MODEL_REVISIONS, default=MODEL)
    parser.add_argument("--revision")
    parser.add_argument("--training-cells", nargs="+", default=["grpo_only", "sft_grpo"])
    args = parser.parse_args()
    result = prepare_protocol(
        args.dataset_root, args.output, model=args.model, revision=args.revision, training_cells=args.training_cells
    )
    sys.stdout.write(json.dumps({stage: record["rows"] for stage, record in result["splits"].items()}) + "\n")


if __name__ == "__main__":
    main()
