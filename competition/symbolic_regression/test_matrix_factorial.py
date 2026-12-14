"""Focused factorial role isolation and validation-only checkpoint scoring checks."""

import hashlib
import json
from copy import deepcopy

import pytest

from competition.symbolic_regression import matrix_factorial_evaluate as evaluate
from competition.symbolic_regression import matrix_factorial_protocol as protocol
from competition.symbolic_regression import matrix_reward, matrix_tasks

pytest_plugins = ["competition.symbolic_regression.test_matrix_evaluate"]


def synthetic_manifest():
    result = {"tasks": [], "pilot_task_ids": [], "source_audit_not_for_prompts": {}}
    for family in range(9):
        partition = "validation" if family < 6 else "held_out"
        for index in range(4):
            identifier = f"matrix-{family * 10 + index:05d}"
            result["tasks"].append({"id": identifier, "task_partition": partition})
            result["source_audit_not_for_prompts"][identifier] = {"family": f"secret-family-{family}"}
            if index == 0:
                result["pilot_task_ids"].append(identifier)
        if family < 6:
            identifier = f"matrix-{family * 10 + 9:05d}"
            result["tasks"].append({"id": identifier, "task_partition": "train"})
            result["source_audit_not_for_prompts"][identifier] = {"family": f"secret-family-{family}"}
    return result


def test_deterministic_balanced_roles_exclude_training_pilot_and_each_other():
    manifest = synthetic_manifest()
    roles = protocol.select_task_ids(manifest)
    assert {key: len(value) for key, value in roles.items()} == {
        "train": 6,
        "preflight": 2,
        "checkpoint": 6,
        "final": 12,
    }
    assert not set(roles["checkpoint"]) & set(roles["final"])
    assert not (set(roles["checkpoint"]) | set(roles["final"])) & (
        set(roles["train"]) | set(manifest["pilot_task_ids"])
    )
    assert set(roles["preflight"]) <= set(roles["train"])
    audit = manifest["source_audit_not_for_prompts"]
    assert len({audit[identifier]["family"] for identifier in roles["preflight"]}) == 2
    for family in range(6):
        expected = sorted(
            [
                entry["id"]
                for entry in manifest["tasks"]
                if entry["task_partition"] == "validation"
                and audit[entry["id"]]["family"] == f"secret-family-{family}"
                and entry["id"] not in manifest["pilot_task_ids"]
            ],
            key=lambda value: hashlib.sha256(value.encode()).hexdigest(),
        )
        assert expected[0] in roles["checkpoint"] and expected[1] in roles["final"]
    changed = deepcopy(manifest)
    for entry in changed["tasks"]:
        entry["error"] = 999 if entry["id"] in roles["final"] else 0
    assert protocol.select_task_ids(changed) == roles


def test_generic_addendum_preserves_entire_numeric_matrix():
    prompt = [
        {"role": "system", "content": matrix_tasks.SYSTEM},
        {"role": "user", "content": "x0,y\n" + "\n".join(f"{i},{i}" for i in range(144))},
    ]
    changed = protocol.transform_prompt(prompt)
    assert changed[1] == prompt[1] and len(changed[1]["content"].splitlines()) == 145
    assert changed[0]["content"] == matrix_tasks.SYSTEM + " " + protocol.SYSTEM_ADDENDUM
    assert prompt[0]["content"] == matrix_tasks.SYSTEM


@pytest.fixture
def protocol_dataset(tmp_path, monkeypatch):
    root = tmp_path / "dataset"
    root.mkdir()
    manifest = synthetic_manifest()
    (root / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(matrix_tasks, "load_manifest", lambda _: manifest)

    def load_rows(directory, partition):
        return [
            {
                "id": entry["id"],
                "task_id": entry["id"],
                "task_partition": partition,
                "prompt": [{"role": "system", "content": "generic"}, {"role": "user", "content": "x0,y\n0,0"}],
            }
            for entry in manifest["tasks"] if entry["task_partition"] == partition
        ]

    monkeypatch.setattr(matrix_tasks, "load_rows", load_rows)
    return root


@pytest.mark.parametrize(
    ("model", "training_cells", "expected"),
    [
        ("Qwen/Qwen3-32B", ("grpo_only", "sft_grpo"), list(protocol.CELLS)),
        ("Qwen/Qwen3-14B", ("sft_grpo",), ["original", "cookbook_sft", "sft_grpo"]),
    ],
)
def test_protocol_freezes_selected_model_and_training_cells(protocol_dataset, tmp_path, model, training_cells, expected):
    output = tmp_path / "protocol"
    prepared = protocol.prepare_protocol(protocol_dataset, output, model=model, training_cells=training_cells)
    loaded = protocol.load_protocol(protocol_dataset, output)
    assert loaded == prepared
    assert loaded["model"] == model and loaded["revision"] == protocol.MODEL_REVISIONS[model]
    assert list(loaded["cells"]) == expected
    assert loaded["splits"]["final"]["rows"] == 12
    assert set(loaded["splits"]["checkpoint"]["task_ids"]).isdisjoint(loaded["splits"]["final"]["task_ids"])


@pytest.mark.parametrize("mutation", ["revision", "model", "missing_baseline", "cell_label", "numeric_bool"])
def test_protocol_rejects_changed_model_or_cell_contract(protocol_dataset, tmp_path, mutation):
    output = tmp_path / "protocol"
    manifest = protocol.prepare_protocol(
        protocol_dataset, output, model="Qwen/Qwen3-14B", training_cells=("sft_grpo",)
    )
    if mutation == "revision":
        manifest["revision"] = protocol.REVISION
    elif mutation == "model":
        manifest["model"] = "Qwen/Qwen3-32B"
    elif mutation == "missing_baseline":
        del manifest["cells"]["original"]
    elif mutation == "cell_label":
        manifest["cells"]["sft_grpo"] = {**manifest["cells"]["sft_grpo"], "label": "Original"}
    else:
        manifest["cells"]["sft_grpo"] = {**manifest["cells"]["sft_grpo"], "sft": 1}
    (output / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="contract changed"):
        protocol.load_protocol(protocol_dataset, output)


@pytest.mark.parametrize("training_cells", [(), ("grpo_only",), ("sft_grpo", "sft_grpo"), ("sft_grpo", "grpo_only")])
def test_protocol_rejects_unsupported_training_design(protocol_dataset, tmp_path, training_cells):
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match="Training cells"):
        protocol.prepare_protocol(protocol_dataset, output, training_cells=training_cells)
    assert not output.exists()


def test_protocol_refuses_wrong_model_revision_before_writing(protocol_dataset, tmp_path):
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match="frozen revision"):
        protocol.prepare_protocol(protocol_dataset, output, model="Qwen/Qwen3-14B", revision=protocol.REVISION)
    assert not output.exists()


def configure_mock_protocol(monkeypatch, dataset, tmp_path, stage):
    directory = tmp_path / "protocol"
    directory.mkdir(exist_ok=True)
    (directory / "manifest.json").write_text("{}")
    split = "train" if stage == "preflight" else ("validation" if stage == "checkpoint" else "pilot_eval")
    tasks = matrix_tasks.load_rows(dataset, split)
    tasks = [{**task, "prompt": protocol.transform_prompt(task["prompt"])} for task in tasks]
    manifest = {
        "model": protocol.MODEL,
        "revision": protocol.REVISION,
        "cells": protocol.CELLS,
        "dataset_manifest_sha256": matrix_tasks.file_sha256(dataset / "manifest.json"),
        "splits": {stage: {"sha256": "fixture"}},
        "protocol": {
            "stage_seeds": {stage: 123},
            "candidate_selection": "validation reward",
            "coverage_rule": "fixture",
        },
        "family_audit_not_for_prompts": {task["id"]: "fixture" for task in tasks},
    }
    monkeypatch.setattr(protocol, "load_protocol", lambda *args: manifest)
    monkeypatch.setattr(protocol, "load_protocol_rows", lambda *args, **kwargs: tasks)
    response = {"model": protocol.MODEL, "revision": protocol.REVISION, "rows": [], "rendered_prompts": []}
    for index, task in enumerate(tasks):
        encoded = json.dumps(task["prompt"], sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        response["rendered_prompts"].append(
            {"id": task["id"], "messages_sha256": hashlib.sha256(encoded.encode()).hexdigest()}
        )
        for sample in range(8):
            response["rows"].append(
                {
                    "id": task["id"],
                    "sample": sample,
                    "thinking_closed": True,
                    "finish_reason": "eos",
                    "seed": 123 + index,
                    "final_answer": json.dumps({"expression": str(sample)}) if sample < 2 else "invalid",
                }
            )
    return directory, response


@pytest.mark.parametrize("stage", ["checkpoint", "preflight"])
def test_validation_stages_never_score_test_and_keep_all_eight(opposing_dataset, tmp_path, monkeypatch, stage):
    directory, response = configure_mock_protocol(monkeypatch, opposing_dataset, tmp_path, stage)

    def forbidden(*args, **kwargs):
        raise AssertionError("Checkpoint/preflight cannot evaluate row-level test")

    monkeypatch.setattr(matrix_reward.MatrixReward, "evaluate_fitted", forbidden)
    summary = evaluate.evaluate_rollouts(
        opposing_dataset, directory, response, tmp_path / stage, stage=stage, cell="original"
    )
    scores = [candidate["score"]["reward"] for task in summary["tasks"] for candidate in task["candidates"]]
    assert summary["all_tasks"]["mean_all8_valid_reward"] == pytest.approx(sum(scores) / len(scores))
    assert summary["all_tasks"]["valid_candidate_fraction"] == 0.25
    assert summary["group_diagnostics"]["nonzero_variance_group_fraction"] == 1
    assert summary["group_diagnostics"]["groups"] == len(summary["tasks"])
    assert summary["test_rows_scored"] is False
    assert "mean_all8_test_coverage_1pct" not in summary["all_tasks"]


def test_final_selection_committed_before_test_and_not_replaced(opposing_dataset, tmp_path, monkeypatch):
    directory, response = configure_mock_protocol(monkeypatch, opposing_dataset, tmp_path, "final")
    output = tmp_path / "final"
    original = matrix_reward.MatrixReward.evaluate_fitted

    def tracked(self, fit, task_id, split="test"):
        selections = json.loads((output / "selections.json").read_text())
        assert all(task["selected_sample"] == 0 for task in selections["tasks"])
        assert all("test" not in candidate for task in selections["tasks"] for candidate in task["candidates"])
        return original(self, fit, task_id, split)

    monkeypatch.setattr(matrix_reward.MatrixReward, "evaluate_fitted", tracked)
    summary = evaluate.evaluate_rollouts(opposing_dataset, directory, response, output, stage="final", cell="original")
    assert summary["all_tasks"]["mean_all8_test_coverage_1pct"] == 1 / 8
    assert summary["all_tasks"]["mean_selected_test_coverage_1pct"] == 0
    assert all(task["selected_expression"] == "0" for task in summary["tasks"])


@pytest.mark.parametrize("mutation", ["seed", "order", "model", "prompt"])
def test_mismatched_factorial_response_is_rejected(opposing_dataset, tmp_path, monkeypatch, mutation):
    directory, response = configure_mock_protocol(monkeypatch, opposing_dataset, tmp_path, "checkpoint")
    if mutation == "seed":
        response["rows"][0]["seed"] += 1
    elif mutation == "order":
        response["rows"].reverse()
    elif mutation == "model":
        response["model"] = "another model"
    else:
        response["rendered_prompts"][0]["messages_sha256"] = "wrong"
    with pytest.raises(ValueError):
        evaluate.evaluate_rollouts(
            opposing_dataset, directory, response, tmp_path / mutation, stage="checkpoint", cell="original"
        )
    assert not (tmp_path / mutation).exists()


def test_sequential_protocol_rejects_unrequested_cell_before_scoring(opposing_dataset, tmp_path, monkeypatch):
    directory, response = configure_mock_protocol(monkeypatch, opposing_dataset, tmp_path, "final")
    manifest = protocol.load_protocol(opposing_dataset, directory)
    manifest["cells"] = protocol.selected_cells(("sft_grpo",))

    def forbidden(*args, **kwargs):
        raise AssertionError("An unrequested cell must not be scored")

    monkeypatch.setattr(matrix_reward, "MatrixReward", forbidden)
    with pytest.raises(ValueError, match="cell"):
        evaluate.evaluate_rollouts(
            opposing_dataset, directory, response, tmp_path / "unrequested", stage="final", cell="grpo_only"
        )
    assert not (tmp_path / "unrequested").exists()
