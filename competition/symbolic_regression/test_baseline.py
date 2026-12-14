"""Check frozen baseline inputs, complete generation groups and validation-only equation selection."""

import hashlib
import json

import numpy as np
import pytest

from competition.symbolic_regression import baseline
from competition.symbolic_regression.dataset import BASELINE_SCHEMA, DATASET_SCHEMA, TASK_SCHEMA


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def exported_dataset(tmp_path):
    directory = tmp_path / "dataset"
    task = directory / "example"
    task.mkdir(parents=True)
    np.save(task / "X.npy", np.array([-1, 0, 1, 2, 3, 4, 5], dtype=float)[:, None], allow_pickle=False)
    np.save(task / "y.npy", np.array([-1, 0, 1, 2, 3, -4, -5], dtype=float), allow_pickle=False)
    np.save(task / "row_split.npy", np.array(["train"] * 3 + ["valid"] * 2 + ["test"] * 2), allow_pickle=False)
    _write_json(
        task / "task.json",
        {
            "schema": TASK_SCHEMA,
            "id": "example/validation-test-conflict",
            "slug": "example",
            "family": "example",
            "task_partition": "held_out",
            "feature_names": ["distance"],
            "feature_aliases": ["x0"],
            "feature_scales": [1.0],
            "y_scale": 1.0,
            "input_meanings": {"x0": "distance"},
            "title": "Numerical example",
            "description": "Predict the response.",
        },
    )
    entry = {
        "slug": "example",
        "id": "example/validation-test-conflict",
        "family": "example",
        "task_partition": "held_out",
        "path": "example",
        "hashes": {path.name: _digest(path) for path in sorted(task.iterdir())},
    }
    _write_json(directory / "manifest.json", {"schema": DATASET_SCHEMA, "tasks": [entry]})
    _write_json(
        directory / "baseline_tasks.json",
        {
            "schema": BASELINE_SCHEMA,
            "dataset_manifest_sha256": _digest(directory / "manifest.json"),
            "selection": "One predefined example task.",
            "tasks": [entry],
        },
    )
    return directory


def _freeze_generations(dataset, tmp_path, completions):
    requests = tmp_path / "requests.json"
    frozen = baseline.prepare(dataset, requests, revision="a" * 40, samples=len(completions))
    generations = tmp_path / "generations.json"
    _write_json(
        generations,
        {
            "model": frozen["model"],
            "revision": frozen["revision"],
            "samples_per_task": frozen["samples_per_task"],
            "request_sha256": _digest(requests),
            "rows": [
                {
                    "slug": "example",
                    "id": frozen["tasks"][0]["id"],
                    "sample": sample,
                    "completion": completion,
                    "finish_reason": "eos",
                }
                for sample, completion in enumerate(completions)
            ],
        },
    )
    return requests, generations


def test_prepare_freezes_only_fitting_observations(exported_dataset, tmp_path):
    requests = tmp_path / "requests.json"
    frozen = baseline.prepare(exported_dataset, requests, revision="a" * 40, samples=2)
    prompt = frozen["tasks"][0]["messages"][-1]["content"]
    assert prompt.split("x0,y\n", 1)[1].splitlines() == ["-1,-1", "0,0", "1,1"]
    assert frozen["dataset_manifest_sha256"] == _digest(exported_dataset / "manifest.json")
    original = requests.read_bytes()
    with pytest.raises(FileExistsError):
        baseline.prepare(exported_dataset, requests, revision="b" * 40, samples=8)
    assert requests.read_bytes() == original


def test_validation_selects_even_when_another_equation_predicts_test_perfectly(
    exported_dataset, tmp_path, monkeypatch
):
    requests, generations = _freeze_generations(
        exported_dataset, tmp_path, ['{"expression":"-x0"}', '{"expression":"x0"}']
    )
    output = tmp_path / "scores"
    calls = []
    evaluate = baseline.evaluate_expression

    def recorded_evaluation(fit, task, split):
        persisted = json.loads((output / "selection.json").read_text())
        assert persisted["example"]["selected"]["sample"] == 1
        calls.append((fit["expression"], split))
        return evaluate(fit, task, split)

    monkeypatch.setattr(baseline, "evaluate_expression", recorded_evaluation)
    report = baseline.score(exported_dataset, requests, generations, output)
    result = report["tasks"]["example"]
    assert result["selected_sample"] == 1
    assert result["selected"]["expression"] == "x0"
    assert result["selected"]["valid_nmse"] == 0
    assert result["test"]["mse"] == 82
    assert result["test"]["nmse"] == 123
    assert result["valid_replies"] == 2
    assert calls == [("x0", "test")]
    selection = json.loads((output / "selection.json").read_text())
    assert all("test_nmse" not in candidate["fit"] for candidate in selection["example"]["candidates"])


@pytest.mark.parametrize("defect", ["missing", "duplicate", "extra", "wrong_task_id"])
def test_generation_groups_must_match_frozen_tasks(exported_dataset, tmp_path, defect):
    requests, generations = _freeze_generations(
        exported_dataset, tmp_path, ['{"expression":"x0"}', '{"expression":"-x0"}']
    )
    payload = json.loads(generations.read_text())
    if defect == "missing":
        payload["rows"].pop()
    elif defect == "duplicate":
        payload["rows"].append(payload["rows"][0].copy())
    elif defect == "extra":
        payload["rows"].append({**payload["rows"][0], "slug": "unrequested"})
    else:
        payload["rows"][0]["id"] = "different-task"
    _write_json(generations, payload)
    output = tmp_path / "scores"
    with pytest.raises(ValueError):
        baseline.score(exported_dataset, requests, generations, output)
    assert not output.exists()


@pytest.mark.parametrize(
    ("field", "value"),
    [("request_sha256", "0" * 64), ("revision", "b" * 40), ("model", "another-model"), ("samples_per_task", 7)],
)
def test_generation_provenance_must_match_requests(exported_dataset, tmp_path, field, value):
    requests, generations = _freeze_generations(exported_dataset, tmp_path, ['{"expression":"x0"}'])
    payload = json.loads(generations.read_text())
    payload[field] = value
    _write_json(generations, payload)
    output = tmp_path / "scores"
    with pytest.raises(ValueError):
        baseline.score(exported_dataset, requests, generations, output)
    assert not output.exists()


@pytest.mark.parametrize("artifact", ["manifest.json", "example/y.npy"])
def test_prepare_rejects_changed_dataset_files(exported_dataset, tmp_path, artifact):
    path = exported_dataset / artifact
    path.write_bytes(path.read_bytes() + b" ")
    requests = tmp_path / "requests.json"
    with pytest.raises(ValueError, match="changed|differs"):
        baseline.prepare(exported_dataset, requests, revision="a" * 40, samples=1)
    assert not requests.exists()


@pytest.mark.parametrize("artifact", ["manifest.json", "example/X.npy", "example/y.npy", "example/task.json"])
def test_score_rejects_dataset_mutation_after_requests_are_frozen(exported_dataset, tmp_path, artifact):
    requests, generations = _freeze_generations(exported_dataset, tmp_path, ['{"expression":"x0"}'])
    path = exported_dataset / artifact
    if artifact.endswith(".npy"):
        values = np.load(path, allow_pickle=False)
        values[0] += 0.125
        np.save(path, values, allow_pickle=False)
    else:
        path.write_bytes(path.read_bytes() + b" ")
    output = tmp_path / "scores"
    with pytest.raises(ValueError, match="changed|differs"):
        baseline.score(exported_dataset, requests, generations, output)
    assert not output.exists()


def test_invalid_candidates_never_reach_test_equation_evaluation(exported_dataset, tmp_path, monkeypatch):
    requests, generations = _freeze_generations(
        exported_dataset, tmp_path, ["not an equation object", '{"expression":"x99"}']
    )

    def refused_evaluation(*args, **kwargs):
        raise AssertionError("Invalid candidates must never be evaluated on test rows")

    monkeypatch.setattr(baseline, "evaluate_expression", refused_evaluation)
    output = tmp_path / "scores"
    report = baseline.score(exported_dataset, requests, generations, output)
    result = report["tasks"]["example"]
    assert result["status"] == "no_valid_equation"
    assert result["valid_replies"] == 0
    assert result["selected"] is None
    assert result["test"] is None
    selection = json.loads((output / "selection.json").read_text())
    assert all(not candidate["fit"]["valid"] for candidate in selection["example"]["candidates"])
