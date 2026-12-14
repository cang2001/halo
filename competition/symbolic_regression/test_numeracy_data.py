"""Exact-number grading and pinned Number Cookbook generation checks."""

import hashlib
import json
import os
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import pytest

from competition.symbolic_regression import numeracy_data as data


@pytest.mark.parametrize(
    ("actual", "answer"),
    [
        ("12.000", "1.2e1"),
        ("+0.50", "5e-1"),
        ("-0", "0.0"),
        ("12345678901234567890.123456789", "12345678901234567890.123456789"),
    ],
)
def test_exact_equivalent_numbers_receive_reward(actual, answer):
    assert data.score_completion(actual, {"answer": answer}) == 1.0


@pytest.mark.parametrize(
    "text",
    [
        "0.30000000000000001",
        "0.3000000000000000000000001",
        "0.29999999999999999",
        "The answer is 0.3",
        "0.3 0.3",
        "0.3\n0.3",
        "\\boxed{0.3}",
        "```0.3```",
        "3/10",
        "NaN",
        "Infinity",
        "3,0",
        "0.3e999",
        "０.３",
        "1-0.7",
        "",
        None,
    ],
)
def test_near_answers_and_format_gaming_receive_no_reward(text):
    assert data.score_completion(text, "0.3") == 0.0


def test_large_numbers_do_not_collapse_to_float_equality():
    assert data.score_completion("100000000000000000001", "100000000000000000000") == 0
    assert data.parse_number("1.2345678901234567890123456789") == Fraction(Decimal("1.2345678901234567890123456789"))


def test_reward_callback_handles_text_and_conversational_completions():
    assert data.reward_function(["12", [{"role": "assistant", "content": "1.2e1"}], []], ["12"] * 3) == [1, 1, 0]
    with pytest.raises(ValueError):
        data.reward_function(["12"], [])
    with pytest.raises(ValueError):
        data.score_completion("12", "invalid reference")


@pytest.fixture
def cookbook_source():
    path = Path(os.environ.get("NUMBER_COOKBOOK_SOURCE", "/cookbook-source"))
    if not path.is_dir():
        pytest.skip("Mount the pinned Number Cookbook source at /cookbook-source or set NUMBER_COOKBOOK_SOURCE")
    return path


def test_generated_splits_are_exact_balanced_disjoint_and_deterministic(cookbook_source, tmp_path):
    options = {"train_count": 120, "validation_count": 24, "test_count": 24, "longer_count": 24}
    first = data.export_dataset(cookbook_source, tmp_path / "first", **options)
    second = data.export_dataset(cookbook_source, tmp_path / "second", **options)
    assert first == second
    assert first["upstream"]["commit"] == data.COOKBOOK_COMMIT
    pair_keys = set()
    for split, record in first["splits"].items():
        path = tmp_path / "first" / record["file"]
        assert path.read_bytes() == (tmp_path / "second" / record["file"]).read_bytes()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(rows) == record["rows"]
        assert len(record["stratum_counts"]) == 12
        assert len(set(record["stratum_counts"].values())) == 1
        for row in rows:
            assert row["operand_pair_sha256"] not in pair_keys
            pair_keys.add(row["operand_pair_sha256"])
            a, b = (data.parse_number(value) for value in row["operands"])
            expected = {"max": max(a, b), "add": a + b, "sub": a - b, "multiply_hard": a * b}[row["task"]]
            assert data.parse_number(row["answer"]) == expected
            assert data.score_completion(row["answer"], row) == 1
            assert row["split"] == split
            if row["task"] == "sub":
                assert a >= b
            if split == "test_longer":
                assert 7 <= row["requested_length"] <= 8
            else:
                assert 2 <= row["requested_length"] <= 6
            if row["domain"] == "ScientificNotation":
                assert all(0 <= int(value.split("e")[1]) <= 6 for value in row["operands"])
        requests = json.loads((tmp_path / "first" / record["requests_file"]).read_text())
        assert [task["messages"] for task in requests["tasks"]] == [row["prompt"] for row in rows]
        assert requests["examples_sha256"] == record["sha256"]
        assert all("answer" not in task for task in requests["tasks"])
    assert len(pair_keys) == sum(record["rows"] for record in first["splits"].values())
    with pytest.raises(FileExistsError):
        data.export_dataset(cookbook_source, tmp_path / "first", **options)


def test_upstream_operations_and_preprocessing_are_reused(cookbook_source, monkeypatch, tmp_path):
    numbers, tasks, provenance = data._load_cookbook(cookbook_source)
    calls = Counter()
    for method_name in ("preprocess_data", "calc_result", "instruction", "operator"):
        original = getattr(tasks.Task, method_name)

        def tracked(self, *args, _method=method_name, _original=original, **kwargs):
            calls[_method] += 1
            return _original(self, *args, **kwargs)

        monkeypatch.setattr(tasks.Task, method_name, tracked)
    monkeypatch.setattr(data, "_load_cookbook", lambda source: (numbers, tasks, provenance))
    data.export_dataset(
        cookbook_source, tmp_path / "data", train_count=12, validation_count=0, test_count=0, longer_count=0
    )
    assert calls["preprocess_data"] >= 12
    assert calls["calc_result"] == calls["instruction"] == calls["operator"] == 12


def test_wrong_upstream_pin_is_rejected(tmp_path):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(data.subprocess, "check_output", lambda *args, **kwargs: "0" * 40)
        with pytest.raises(ValueError, match="pinned commit"):
            data._load_cookbook(tmp_path)


def test_zero_exponent_bound_is_refused_before_loading_source(tmp_path):
    with pytest.raises(ValueError, match="subtraction needs exponent 1"):
        data.export_dataset(tmp_path / "missing-source", tmp_path / "output", max_exponent=0)
