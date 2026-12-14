"""Isolation checks for anonymous matrix exports, using small hand-built source datasets."""

import hashlib
import json
from copy import deepcopy

import numpy as np
import pytest

from competition.symbolic_regression import dataset, matrix_tasks


@pytest.fixture
def source_dataset(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    entries = []
    for index, (partition, family) in enumerate(
        [
            ("train", "SECRET_FAMILY"),
            ("validation", "SECRET_FAMILY"),
            ("validation", "SECRET_FAMILY"),
            ("held_out", "OTHER_SECRET_FAMILY"),
        ]
    ):
        directory = source / f"semantic-{index}"
        directory.mkdir()
        x = np.column_stack([np.linspace(-2, 3, 240), np.cos(np.arange(240))])
        y = 1.25 * np.square(x[:, 0]) - 0.4 * x[:, 1] + 0.2
        split = np.array(["train"] * 144 + ["valid"] * 48 + ["test"] * 48)
        metadata = {
            "schema": dataset.TASK_SCHEMA,
            "id": f"SECRET_ID_{index}",
            "slug": directory.name,
            "task_partition": partition,
            "family": family,
            "title": "SECRET_TITLE",
            "description": "SECRET_REFERENCE_FORMULA",
            "feature_names": ["SECRET_NAME_A", "SECRET_NAME_B"],
            "input_meanings": {"x0": "SECRET_UNITS", "x1": "SECRET_UNITS"},
            "feature_aliases": ["x0", "x1"],
            "feature_scales": np.max(np.abs(x[:144]), axis=0).tolist(),
            "y_scale": float(np.max(np.abs(y[:144]))),
        }
        for name, values in zip(matrix_tasks.ARRAY_FILES, (x, y, split), strict=True):
            np.save(directory / name, values, allow_pickle=False)
        matrix_tasks.write_json(directory / "task.json", metadata)
        (directory / "oracle.json").write_text("This deliberately is not JSON. SECRET_ORACLE")
        (directory / "messages.json").write_text("SECRET_OLD_PROMPT")
        entries.append(
            {
                "path": directory.name,
                "task_partition": partition,
                "family": family,
                "hashes": {name: matrix_tasks.file_sha256(directory / name) for name in matrix_tasks.TASK_FILES},
            }
        )
    matrix_tasks.write_json(source / "manifest.json", {"schema": dataset.DATASET_SCHEMA, "tasks": entries})
    return source


@pytest.fixture
def prepared_dataset(source_dataset, tmp_path):
    output = tmp_path / "prepared"
    matrix_tasks.prepare(source_dataset, output)
    return output


def test_matrix_prompt_exposes_all_fit_rows_and_ignores_metadata_or_holdouts(source_dataset):
    task = dataset.load_task(source_dataset / "semantic-0")
    messages = matrix_tasks.build_messages(task)
    csv = messages[1]["content"].splitlines()
    assert csv[0] == "x0,x1,y"
    assert len(csv) == 145
    displayed = np.array([[float(value) for value in line.split(",")] for line in csv[1:]])
    np.testing.assert_allclose(displayed[:, :-1], task["X"][:144], rtol=5e-6, atol=5e-7)
    np.testing.assert_allclose(displayed[:, -1], task["y"][:144], rtol=5e-6, atol=5e-7)
    changed = deepcopy(task)
    changed["metadata"] = {"anything": "SECRET_ALL_METADATA_CHANGED"}
    changed["X"][144:] = np.nan
    changed["y"][144:] = np.nan
    assert matrix_tasks.build_messages(changed) == messages
    assert "SECRET" not in json.dumps(messages)
    changed["split"][0] = "valid"
    with pytest.raises(ValueError, match="144"):
        matrix_tasks.build_messages(changed)


def test_export_preserves_numeric_bytes_and_strips_all_semantic_artifacts(source_dataset, prepared_dataset):
    manifest = matrix_tasks.load_manifest(prepared_dataset)
    assert manifest["task_counts"] == {"train": 1, "validation": 2, "held_out": 1}
    for entry in manifest["tasks"]:
        directory = prepared_dataset / entry["path"]
        source = source_dataset / manifest["source_audit_not_for_prompts"][entry["id"]]["source_path"]
        assert {path.name for path in directory.iterdir()} == set(matrix_tasks.TASK_FILES)
        for name in matrix_tasks.ARRAY_FILES:
            assert (directory / name).read_bytes() == (source / name).read_bytes()
        loaded = matrix_tasks.load_matrix_task(prepared_dataset, entry["id"])
        original = dataset.load_task(source)
        np.testing.assert_array_equal(loaded["X"], original["X"])
        np.testing.assert_array_equal(loaded["y"], original["y"])
        assert set(loaded["metadata"]) == matrix_tasks.METADATA_FIELDS
        assert "SECRET" not in json.dumps(loaded["metadata"])
    for partition in matrix_tasks.PARTITIONS:
        rows = matrix_tasks.load_rows(prepared_dataset, partition)
        assert all(row["task_partition"] == partition for row in rows)
        assert "SECRET" not in json.dumps(rows)
    # Source files are still exactly those referenced by the immutable source manifest.
    source_manifest = json.loads((source_dataset / "manifest.json").read_text())
    for entry in source_manifest["tasks"]:
        for name, expected in entry["hashes"].items():
            assert matrix_tasks.file_sha256(source_dataset / entry["path"] / name) == expected


def test_pilot_selection_is_frozen_by_id_and_not_performance(prepared_dataset):
    manifest = matrix_tasks.load_manifest(prepared_dataset)
    pilot = matrix_tasks.load_rows(prepared_dataset, "pilot_eval")
    validation_ids = [entry["id"] for entry in manifest["tasks"] if entry["task_partition"] == "validation"]
    expected = min(validation_ids, key=lambda identifier: hashlib.sha256(identifier.encode()).hexdigest())
    assert [row["task_partition"] for row in pilot] == ["validation", "held_out"]
    assert pilot[0]["id"] == expected
    assert [row["id"] for row in pilot] == manifest["pilot_task_ids"]
    assert all(row["task_partition"] != "train" for row in pilot)


def test_mutated_task_or_prompt_bytes_are_rejected(prepared_dataset):
    manifest = matrix_tasks.load_manifest(prepared_dataset)
    entry = manifest["tasks"][0]
    path = prepared_dataset / entry["path"] / "X.npy"
    original = path.read_bytes()
    path.write_bytes(original + b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        matrix_tasks.load_rows(prepared_dataset, "train")
    path.write_bytes(original)
    split = prepared_dataset / "train.jsonl"
    split.write_text(split.read_text() + "\n")
    with pytest.raises(ValueError, match="JSONL hash mismatch"):
        matrix_tasks.load_rows(prepared_dataset, "train")


def test_source_normalization_cannot_use_hidden_rows(source_dataset, tmp_path):
    manifest_path = source_dataset / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    entry = manifest["tasks"][0]
    metadata_path = source_dataset / entry["path"] / "task.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["feature_scales"][0] = 3.0  # Full-data maximum, larger than fitting-only maximum.
    matrix_tasks.write_json(metadata_path, metadata)
    entry["hashes"]["task.json"] = matrix_tasks.file_sha256(metadata_path)
    matrix_tasks.write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match="exclusively on fitting"):
        matrix_tasks.prepare(source_dataset, tmp_path / "bad")


def test_export_refuses_existing_destination_or_overlapping_families(source_dataset, prepared_dataset, tmp_path):
    with pytest.raises(FileExistsError):
        matrix_tasks.prepare(source_dataset, prepared_dataset)
    path = source_dataset / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["tasks"][-1]["family"] = "SECRET_FAMILY"
    matrix_tasks.write_json(path, manifest)
    with pytest.raises(ValueError, match="overlap"):
        matrix_tasks.prepare(source_dataset, tmp_path / "overlap")
