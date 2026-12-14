"""Check numerical evaluation coverage, frozen provenance, and treatment of truncated replies."""

import hashlib
import json

import pytest

from competition.symbolic_regression import numeracy_evaluate as evaluation
from competition.symbolic_regression.numeracy_data import MODEL, MODEL_REVISION


def _write(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n")


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def records(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    manifest = {"splits": {}}
    specifications = {
        "validation": [("v0", "Integer", "add", "3"), ("v1", "Float", "multiply_hard", "0.3")],
        "test": [("t0", "Integer", "max", "7")],
        "test_longer": [("l0", "ScientificNotation", "sub", "10")],
    }
    examples = []
    for split, specifications_for_split in specifications.items():
        rows = [
            {
                "id": identifier,
                "split": split,
                "domain": domain,
                "task": task,
                "difficulty": "length-2" if split != "test_longer" else "length-7",
                "answer": answer,
                "prompt": [{"role": "user", "content": f"Frozen numerical question {identifier}"}],
            }
            for identifier, domain, task, answer in specifications_for_split
        ]
        path = dataset / f"{split}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        manifest["splits"][split] = {"file": path.name, "sha256": _sha(path), "rows": len(rows)}
        examples.extend(rows)
    _write(dataset / "manifest.json", manifest)
    requests = tmp_path / "requests.json"
    evaluation.prepare(dataset, requests, samples=2)
    completions = {"v0": ["3", "4"], "v1": ["0.30", "0.3000000000000000001"], "t0": ["7", "7.0"], "l0": ["9", "11"]}
    generations = tmp_path / "generations.json"
    payload = {
        "model": MODEL,
        "revision": MODEL_REVISION,
        "request_sha256": _sha(requests),
        "samples_per_task": 2,
        "seed": 17,
        "gpu": "test",
        "sampling": {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "max_new_tokens": 256},
        "rows": [
            {"id": row["id"], "slug": row["id"], "sample": sample, "completion": text, "finish_reason": "eos"}
            for row in examples
            for sample, text in enumerate(completions[row["id"]])
        ],
    }
    _write(generations, payload)
    return {"dataset": dataset, "requests": requests, "generations": generations, "output": tmp_path / "score.json"}


def _score(records):
    return evaluation.score(records["dataset"], records["requests"], records["generations"], records["output"])


def test_exact_aggregation_preserves_splits_and_reward_diversity(records):
    result = _score(records)
    validation = result["metrics"]["validation"]
    assert validation["questions"] == 2
    assert validation["completions"] == 4
    assert validation["accuracy"] == 0.5
    assert validation["macro_stratum_accuracy"] == 0.5
    assert validation["mixed_reward_group_rate"] == 1
    assert validation["invalid_format_rate"] == validation["truncation_rate"] == 0
    assert result["metrics"]["test"]["all_correct_group_rate"] == 1
    assert result["metrics"]["test_longer"]["all_wrong_group_rate"] == 1
    assert result["generations_sha256"] == _sha(records["generations"])
    assert result["seed"] == 17
    assert result["gpu"] == "test"
    requests = json.loads(records["requests"].read_text())
    assert requests["samples_per_task"] == 2
    assert all("answer" not in task for task in requests["tasks"])
    with pytest.raises(FileExistsError):
        _score(records)


def test_truncated_correct_number_receives_zero_reward(records):
    generated = json.loads(records["generations"].read_text())
    generated["rows"][0]["finish_reason"] = "length"
    _write(records["generations"], generated)
    result = _score(records)
    sample = result["groups"][0]["samples"][0]
    assert sample["valid_number"]
    assert sample["truncated"]
    assert not sample["correct"]
    assert result["metrics"]["validation"]["accuracy"] == 0.25
    assert result["metrics"]["validation"]["truncation_rate"] == 0.25


@pytest.mark.parametrize(
    "defect", ["missing", "duplicate", "unknown", "wrong_slug", "extra_index", "invalid_finish", "float_index"]
)
def test_missing_extra_or_malformed_samples_are_rejected(records, defect):
    payload = json.loads(records["generations"].read_text())
    if defect == "missing":
        payload["rows"].pop()
    elif defect == "duplicate":
        payload["rows"].append(payload["rows"][0].copy())
    elif defect == "unknown":
        payload["rows"][0].update(id="unknown", slug="unknown")
    elif defect == "wrong_slug":
        payload["rows"][0]["slug"] = "wrong"
    elif defect == "extra_index":
        payload["rows"][0]["sample"] = 2
    elif defect == "invalid_finish":
        payload["rows"][0]["finish_reason"] = "unknown"
    else:
        payload["rows"][0]["sample"] = 0.0
    _write(records["generations"], payload)
    with pytest.raises(ValueError):
        _score(records)
    assert not records["output"].exists()


def test_lowering_declared_sample_count_cannot_hide_missing_samples(records):
    payload = json.loads(records["generations"].read_text())
    payload["samples_per_task"] = 1
    payload["rows"] = [row for row in payload["rows"] if row["sample"] == 0]
    _write(records["generations"], payload)
    with pytest.raises(ValueError, match="sample"):
        _score(records)


def test_legacy_requests_require_an_explicit_matching_sample_budget(records):
    requests = json.loads(records["requests"].read_text())
    del requests["samples_per_task"]
    _write(records["requests"], requests)
    frozen_bytes = records["requests"].read_bytes()
    generated = json.loads(records["generations"].read_text())
    generated["request_sha256"] = _sha(records["requests"])
    _write(records["generations"], generated)
    with pytest.raises(ValueError, match="explicit expected_samples"):
        _score(records)
    with pytest.raises(ValueError, match="samples_per_task"):
        evaluation.score(
            records["dataset"], records["requests"], records["generations"], records["output"], expected_samples=1
        )
    result = evaluation.score(
        records["dataset"], records["requests"], records["generations"], records["output"], expected_samples=2
    )
    assert result["samples_per_question"] == 2
    assert result["metrics"]["validation"]["accuracy"] == 0.5
    assert records["requests"].read_bytes() == frozen_bytes


@pytest.mark.parametrize("defect", ["prompt", "model", "revision"])
def test_changed_requests_are_rejected_even_with_updated_generation_hash(records, defect):
    requests = json.loads(records["requests"].read_text())
    if defect == "prompt":
        requests["tasks"][0]["messages"][0]["content"] += " changed"
    else:
        requests[defect] = "changed"
    _write(records["requests"], requests)
    payload = json.loads(records["generations"].read_text())
    payload["request_sha256"] = _sha(records["requests"])
    _write(records["generations"], payload)
    with pytest.raises(ValueError):
        _score(records)


@pytest.mark.parametrize("field", ["model", "revision", "request_sha256"])
def test_generation_provenance_must_match_frozen_requests(records, field):
    payload = json.loads(records["generations"].read_text())
    payload[field] = "changed"
    _write(records["generations"], payload)
    with pytest.raises(ValueError):
        _score(records)


def test_changed_dataset_bytes_are_rejected(records):
    path = records["dataset"] / "validation.jsonl"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="hash mismatch"):
        _score(records)


def test_pinned_32b_changes_only_model_metadata_and_preserves_scores(records):
    original_requests = json.loads(records["requests"].read_text())
    original_result = _score(records)
    model = "Qwen/Qwen3-32B"
    revision = evaluation.MODEL_REVISIONS[model]
    requests32 = records["requests"].with_name("requests32.json")
    evaluation.prepare(records["dataset"], requests32, samples=2, model=model, reference_requests=records["requests"])
    expected_requests = {**original_requests, "model": model, "revision": revision}
    assert json.loads(requests32.read_text()) == expected_requests
    generated = json.loads(records["generations"].read_text())
    generated.update(model=model, revision=revision, request_sha256=_sha(requests32))
    _write(records["generations"], generated)
    result = evaluation.score(
        records["dataset"], requests32, records["generations"], records["output"].with_name("score32.json")
    )
    assert result["model"] == model
    assert result["revision"] == revision
    assert result["metrics"] == original_result["metrics"]
    assert result["groups"] == original_result["groups"]
    with pytest.raises(ValueError, match="pinned"):
        evaluation.prepare(records["dataset"], requests32.with_name("bad.json"), model=model, revision=MODEL_REVISION)


def test_reference_requests_preserves_legacy_request_schema(records):
    original = json.loads(records["requests"].read_text())
    del original["samples_per_task"]
    _write(records["requests"], original)
    output = records["requests"].with_name("reference-copy.json")
    evaluation.prepare(records["dataset"], output, samples=2, reference_requests=records["requests"])
    assert output.read_bytes() == records["requests"].read_bytes()


def _protocol_reference(records):
    generated = json.loads(records["generations"].read_text())
    generated["thinking"] = False
    generated["packages"] = {"torch": "fixture", "transformers": "fixture", "halo": "fixture"}
    generated["sampling"].update(do_sample=True, batch_size=2)
    tasks = json.loads(records["requests"].read_text())["tasks"]
    indices = {task["id"]: index for index, task in enumerate(tasks)}
    for row in generated["rows"]:
        row["seed"] = generated["seed"] + (indices[row["id"]] // 2) * 2
    reference = records["generations"].with_name("reference.json")
    _write(reference, generated)
    _write(records["generations"], generated)
    return reference, generated


def test_matching_protocol_preserves_metric_and_records_reference_hash(records):
    reference, _ = _protocol_reference(records)
    result = evaluation.score(
        records["dataset"],
        records["requests"],
        records["generations"],
        records["output"],
        reference_generations=reference,
    )
    assert result["metrics"]["validation"]["accuracy"] == 0.5
    assert result["protocol_reference_sha256"] == _sha(reference)


@pytest.mark.parametrize("defect", ["seed", "gpu", "thinking", "temperature", "batch_size", "row_seed"])
def test_changed_protocol_or_batch_seed_is_rejected(records, defect):
    reference, generated = _protocol_reference(records)
    if defect == "row_seed":
        generated["rows"][-1]["seed"] += 1
    elif defect in {"temperature", "batch_size"}:
        generated["sampling"][defect] += 1
    elif defect == "gpu":
        generated[defect] = "different GPU"
    elif defect == "thinking":
        generated[defect] = True
    else:
        generated[defect] += 1
    _write(records["generations"], generated)
    with pytest.raises(ValueError):
        evaluation.score(
            records["dataset"],
            records["requests"],
            records["generations"],
            records["output"],
            reference_generations=reference,
        )


def test_matched_adapter_requires_verified_pinned_provenance(records):
    reference, generated = _protocol_reference(records)
    generated["adapter"] = {"path": "/adapter", "files_sha256": {}}
    _write(records["generations"], generated)
    with pytest.raises(ValueError, match="verified"):
        evaluation.score(
            records["dataset"],
            records["requests"],
            records["generations"],
            records["output"],
            reference_generations=reference,
        )
    hashes = {"adapter_config.json": "a" * 64, "adapter_model.safetensors": "b" * 64}
    generated["adapter"] = {
        "files_sha256": {**hashes, "numeracy_provenance.json": "c" * 64},
        "verified_numeracy_provenance": {
            "record": {"model": MODEL, "revision": MODEL_REVISION, "files": hashes},
            "record_sha256": "c" * 64,
        },
    }
    _write(records["generations"], generated)
    result = evaluation.score(
        records["dataset"],
        records["requests"],
        records["generations"],
        records["output"],
        reference_generations=reference,
    )
    assert result["metrics"]["validation"]["accuracy"] == 0.5
