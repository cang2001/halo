"""Check that paired repair requests retain the original first-turn evidence."""

import pytest

from competition.forecast_pilot.pilot import read_json
from competition.forecast_pilot.selective_repair import repair_plan
from competition.forecast_pilot.selective_requests import REFERENCE_DIR, build_selective_requests


def test_frozen_drafts_and_source_results_match_all_eight_requests():
    payload = build_selective_requests(REFERENCE_DIR)
    old = read_json(REFERENCE_DIR / "generations.json")
    locked = invalid = 0
    for task, prior in zip(payload["tasks"], old["tasks"], strict=True):
        (first,) = [turn for turn in prior["turns"] if turn["kind"] == "features"]
        assert task["id"] == prior["id"] and task["seed"] == first["seed"]
        assert task["initial_messages"] == first["messages"] and task["initial_completion"] == first["completion"]
        assert task["source_symbol"] == prior["source_symbol"]
        plan = repair_plan(task["initial_completion"], task["interface"], task["source_symbol"] is not None)
        assert task["repair_feedback"] == plan["feedback"]
        locked += sum(slot["first_valid"] for slot in plan["slots"])
        invalid += sum(not slot["first_valid"] for slot in plan["slots"])
    assert len(payload["tasks"]) == 8 and (locked, invalid) == (5, 9)


def test_different_reference_bytes_are_rejected(tmp_path):
    (tmp_path / "requests.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="differs from the frozen"):
        build_selective_requests(tmp_path)
