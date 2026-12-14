"""Check matched prompts and score-blind review material."""

import hashlib
import json

from competition.forecast_pilot.pilot import read_json, write_json
from competition.forecast_pilot.validity import LABELS, blind_packet, build_requests


def test_requests_share_context_seed_and_source_choice_across_formats():
    catalog = [{"symbol": "VIX", "title": "Volatility Index", "url": "https://example.invalid/data"}]
    contexts = {industry: {"validation_dates": ["2019-01-02", "2020-12-22"]} for industry in LABELS}
    tasks = build_requests(contexts, catalog)["tasks"]
    assert len({task["id"] for task in tasks}) == len(tasks) == 8
    for first, second in zip(tasks[::2], tasks[1::2], strict=True):
        assert {first["interface"], second["interface"]} == {"infix", "typed"}
        for key in ("industry", "arm", "seed", "system"):
            assert first[key] == second[key]
        assert first.get("source_prompt") == second.get("source_prompt")
        assert ("source_prompt" in first) == (first["arm"] == "web")
        assert "2020-12-22" in first["prompt"] and "2020-12-22" in second["prompt"]
    assert {(t["industry"], t["arm"], t["seed"]) for t in tasks} == {
        ("Chips", "raw", 31),
        ("Rtail", "web", 31),
        ("Chips", "web", 47),
        ("Rtail", "raw", 47),
    }


def test_review_blinds_arm_format_and_metric_and_deduplicates_identical_features(tmp_path):
    write_json(tmp_path / "requests.json", {})
    row = {"selected": "first", "industry": "Chips", "source_record": {"symbol": "VIX", "title": "Volatility Index"}}
    features = [{"name": "move", "formula": "(ext - lag(ext,5))", "rationale": "Five-session index change."}]
    row.update(completion=json.dumps({"features": features}), interface="typed", seed=31, mse=999)
    write_json(
        tmp_path / "generations.json",
        {
            "status": "complete",
            "requests_sha256": hashlib.sha256((tmp_path / "requests.json").read_bytes()).hexdigest(),
            "tasks": [row, {**row, "interface": "infix"}, {**row, "selected": "baseline", "completion": None}],
        },
    )
    blind_packet(tmp_path)
    rows = read_json(tmp_path / "review_packet.json")["features"]
    assert len(rows) == 1 and rows[0]["formula"] == "ext - lag(ext, 5)"
    assert set(rows[0]) == {"id", "industry", "formula", "name", "rationale", "ext"}


def test_interrupted_review_keeps_a_passing_first_turn(tmp_path):
    write_json(tmp_path / "requests.json", {})
    feature = {"name": "last_return", "formula": "lag(r,1)", "rationale": "Previous industry return."}
    turn = {"kind": "features", "validation": {"valid": True, "features": [feature]}}
    write_json(
        tmp_path / "generations.json",
        {
            "status": "interrupted",
            "requests_sha256": hashlib.sha256((tmp_path / "requests.json").read_bytes()).hexdigest(),
            "tasks": [{"industry": "Rtail", "selected": None, "turns": [turn]}],
        },
    )
    blind_packet(tmp_path)
    assert [f["name"] for f in read_json(tmp_path / "review_packet.json")["features"]] == ["last_return"]
