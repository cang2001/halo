"""Real application matrices retain held-out rows and fit preprocessing only on visible data."""

import json
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from competition.forecast_pilot.domain_data import DomainData
from competition.symbolic_regression import real_data_protocol as protocol


@pytest.fixture
def cached_sources(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir()
    specs, datasets = {}, {}
    for number, name in enumerate(protocol.TASKS):
        filename = f"{name}.csv"
        (cache / filename).write_text(f"pinned-source-{name}\n")
        specs[name] = {
            "file": filename,
            "url": f"https://example.org/{filename}",
            "sha256": protocol.file_sha256(cache / filename),
        }
        size = 187
        x = np.column_stack([np.arange(size, dtype=float) + 1, np.arange(size, dtype=float) % 11])
        x[-12:, 0] = 1000000
        x[::7, 1] = np.nan
        y = 2 * np.arange(size, dtype=float) + 3 + number
        y[-12:] = 2000000
        split = np.array(["train"] * 175 + ["valid"] * 5 + ["test"] * 7)
        if name in ("appliances", "traffic", "co2"):
            index = pd.date_range("2000-01-01", periods=size, freq="D")
        else:
            index = pd.Index(np.arange(size) * 3)
        datasets[name] = DomainData(
            pd.DataFrame(x, columns=["SECRET_MEANING_A", "SECRET_MEANING_B"], index=index),
            pd.Series(y, index=index),
            split,
            np.array([f"{part}-group-{i // 3}" for i, part in enumerate(split)]),
        )

    def load(name, supplied_cache, *, include_test):
        assert supplied_cache == cache
        assert include_test is True
        return datasets[name]

    monkeypatch.setattr(protocol, "_source_specs", lambda: deepcopy(specs))
    monkeypatch.setattr(protocol, "load_suite", load)
    return cache, specs, datasets


def test_all_ten_sources_preserve_every_holdout_and_original_order(cached_sources, tmp_path):
    cache, specs, datasets = cached_sources
    before = {path.name: path.read_bytes() for path in cache.iterdir()}
    output = tmp_path / "frozen"
    manifest = protocol.prepare(cache, output)
    assert manifest["sources"] == specs
    assert manifest["model"] == "Qwen/Qwen3-14B"
    assert [entry["source_slug"] for entry in manifest["tasks"]] == list(protocol.TASKS)
    assert manifest["protocol"]["token_audit"]["required_before_generation"] is True
    rows = protocol.load_rows(output)
    assert len(rows) == 10
    for name, entry, row in zip(protocol.TASKS, manifest["tasks"], rows, strict=True):
        task = protocol.load_task(output, entry["id"])
        source = datasets[name]
        assert entry["row_counts"] == {"train": 144, "valid": 5, "test": 7}
        assert np.all(np.diff(task["source_positions"]) > 0)
        np.testing.assert_array_equal(task["split"], source.split[task["source_positions"]])
        np.testing.assert_array_equal(task["groups"], source.groups[task["source_positions"]])
        np.testing.assert_array_equal(task["source_positions"][task["split"] != "train"], np.arange(175, 187))
        np.testing.assert_array_equal(task["y_original"][task["split"] != "train"], source.target.to_numpy()[175:])
        assert task["source_rows"].tolist() == [str(source.features.index[i]) for i in task["source_positions"]]
        prompt = json.dumps(row["prompt"])
        assert "SECRET_" not in prompt
        assert name not in row["prompt"][1]["content"]
        assert len(row["prompt"][1]["content"].splitlines()) == 145
    assert before == {path.name: path.read_bytes() for path in cache.iterdir()}


def test_normalization_imputation_and_selection_ignore_unseen_values(cached_sources, tmp_path):
    cache, _, datasets = cached_sources
    first = tmp_path / "first"
    manifest = protocol.prepare(cache, first)
    task = protocol.load_task(first, manifest["tasks"][0]["id"])
    selected = task["source_positions"][task["split"] == "train"]
    source = datasets["wine"]
    expected_median = np.nanmedian(source.features.to_numpy()[selected], axis=0)
    np.testing.assert_allclose(task["metadata"]["imputation_medians"], expected_median)
    assert max(task["metadata"]["feature_scales"]) < 1000000
    assert task["metadata"]["y_scale"] < 2000000
    # Holdouts and unselected training rows must not influence a fitting prompt.
    hidden = np.ones(len(source.target), dtype=bool)
    hidden[selected] = False
    source.features.iloc[hidden] = 9000000
    source.target.iloc[hidden] = 8000000
    second = tmp_path / "second"
    protocol.prepare(cache, second)
    assert protocol.load_rows(first)[0]["prompt"] == protocol.load_rows(second)[0]["prompt"]
    other = protocol.load_task(second, task["metadata"]["id"])
    assert task["metadata"]["feature_scales"] == other["metadata"]["feature_scales"]
    assert task["metadata"]["imputation_medians"] == other["metadata"]["imputation_medians"]
    np.testing.assert_array_equal(task["source_positions"], other["source_positions"])


class RowCountingTokenizer:
    def apply_chat_template(self, prompt, *, tokenize, add_generation_prompt, enable_thinking):
        assert add_generation_prompt is True and enable_thinking is True
        rendered = prompt[1]["content"]
        if tokenize:
            tokens = self.encode(rendered, add_special_tokens=False)
            return {"input_ids": tokens, "attention_mask": [1] * len(tokens)}
        return rendered

    def encode(self, rendered, *, add_special_tokens):
        assert add_special_tokens is False
        return [1] * (200 * len(rendered.splitlines()))


def test_token_audit_counts_tokens_instead_of_batch_encoding_keys():
    tokenizer = RowCountingTokenizer()
    prompt = [{"role": "system", "content": "system"}, {"role": "user", "content": "x0,y\n1,2\n3,4"}]
    mapping = tokenizer.apply_chat_template(
        prompt, tokenize=True, add_generation_prompt=True, enable_thinking=True
    )
    assert len(mapping) == 2
    rows = [{"task_id": "real-00000", "prompt": prompt}]
    assert protocol.audit_prompt_tokens(rows, tokenizer) == {"real-00000": 600}
    with pytest.raises(ValueError, match="truncation is forbidden"):
        protocol.audit_prompt_tokens(rows, tokenizer, max_prompt_tokens=500)


def test_prompt_budget_uses_one_global_fitting_cap_before_freezing(cached_sources, tmp_path):
    cache, _, _ = cached_sources
    output = tmp_path / "frozen"
    manifest = protocol.prepare(cache, output, tokenizer=RowCountingTokenizer())
    assert manifest["protocol"]["fitting_row_cap"] == 112
    assert manifest["protocol"]["token_audit"]["attempts"] == [
        {"fitting_row_cap": 144, "fits": False},
        {"fitting_row_cap": 128, "fits": False},
        {"fitting_row_cap": 112, "fits": True},
    ]
    assert {entry["row_counts"]["train"] for entry in manifest["tasks"]} == {112}
    assert {entry["row_counts"]["test"] for entry in manifest["tasks"]} == {7}
    rows = protocol.load_rows(output)
    assert protocol.audit_prompt_tokens(rows, RowCountingTokenizer()) == manifest["protocol"]["token_audit"]["counts"]
    with pytest.raises(ValueError, match="truncation is forbidden"):
        protocol.audit_prompt_tokens(rows, RowCountingTokenizer(), max_prompt_tokens=100)


def test_prepare_is_deterministic_and_refuses_existing_destination(cached_sources, tmp_path):
    cache, _, _ = cached_sources
    first, second = tmp_path / "first", tmp_path / "second"
    assert protocol.prepare(cache, first) == protocol.prepare(cache, second)
    assert protocol.load_rows(first) == protocol.load_rows(second)
    with pytest.raises(FileExistsError):
        protocol.prepare(cache, first)


def test_all_sources_are_checked_before_loading_or_writing(cached_sources, tmp_path, monkeypatch):
    cache, specs, _ = cached_sources
    monkeypatch.setattr(protocol, "load_suite", lambda *args, **kwargs: pytest.fail("Source loader entered"))
    missing = cache / specs["co2"]["file"]
    missing.unlink()
    output = tmp_path / "frozen"
    with pytest.raises(FileNotFoundError, match="All ten"):
        protocol.prepare(cache, output)
    assert not output.exists()
    missing.write_text("changed")
    with pytest.raises(ValueError, match="source hash mismatch"):
        protocol.prepare(cache, output)
    assert not output.exists()


@pytest.mark.parametrize("model,revision", [("unapproved/model", None), (protocol.MODEL, "main")])
def test_model_revision_is_pinned(cached_sources, tmp_path, model, revision):
    with pytest.raises(ValueError, match="pinned model"):
        protocol.prepare(cached_sources[0], tmp_path / "frozen", model=model, revision=revision)


def test_artifact_and_prompt_tampering_is_rejected(cached_sources, tmp_path):
    output = tmp_path / "frozen"
    manifest = protocol.prepare(cached_sources[0], output)
    entry = manifest["tasks"][0]
    array_path = output / entry["path"] / "X.npy"
    original = array_path.read_bytes()
    array_path.write_bytes(original + b"corrupt")
    with pytest.raises(ValueError, match="hash mismatch"):
        protocol.load_task(output, entry["id"])
    array_path.write_bytes(original)
    rows_path = output / manifest["rows"]["file"]
    rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
    rows[0]["prompt"][1]["content"] += "\nSECRET_TEST_OUTCOME"
    rows_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    manifest["rows"]["sha256"] = protocol.file_sha256(rows_path)
    protocol.write_json(output / "manifest.json", manifest)
    with pytest.raises(ValueError, match="anonymous fitting matrix"):
        protocol.load_rows(output)


def test_loader_checks_fit_only_scales_and_all_ten_scope(cached_sources, tmp_path):
    output = tmp_path / "frozen"
    manifest = protocol.prepare(cached_sources[0], output)
    entry = manifest["tasks"][0]
    metadata_path = output / entry["path"] / "task.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["y_scale"] = 2000000
    protocol.write_json(metadata_path, metadata)
    entry["hashes"]["task.json"] = protocol.file_sha256(metadata_path)
    protocol.write_json(output / "manifest.json", manifest)
    with pytest.raises(ValueError, match="only the selected fitting"):
        protocol.load_task(output, entry["id"])
    manifest["tasks"].pop()
    protocol.write_json(output / "manifest.json", manifest)
    with pytest.raises(ValueError, match="all ten"):
        protocol.load_manifest(output)
