"""Check the crossed prompt assignments and keep scoring references outside the messages."""

import json
from itertools import product

from competition.forecast_pilot.diagnostic_requests import MODELS, build_requests


def test_crossed_prompts_keep_identical_model_inputs_and_withhold_reference_answers():
    req = build_requests({"Food": {"historical": "food"}, "Trans": {"historical": "transport"}}, {"symbol": "VIX"})
    tasks = req["tasks"]
    assert len(tasks) == 8 and len(req["order"]) == 48
    pairs = {(r["model"], r["task_id"], r["mode"]) for r in req["order"]}
    assert pairs == set(product((m[0] for m in MODELS), (t["id"] for t in tasks), ("free", "hard")))
    for task in tasks:
        assert [m["role"] for m in task["messages"]] == ["system", "user"]
        user = task["messages"][1]["content"]
        assert ('"ext"' in user) == task["has_external"]
        if task["kind"] == "translation":
            assert task["reference_formula"] not in json.dumps(task["messages"])
        else:
            assert task["industry"] in {"Food", "Trans"} and "historical" in user
