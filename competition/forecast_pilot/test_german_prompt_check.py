import json

import numpy as np
import pandas as pd
import pytest

from competition.forecast_pilot import german_prompt_check as check
from competition.forecast_pilot.german_evaluation import _enriched


def test_paired_prompts_change_only_the_user_instruction():
    old = json.loads((check.PILOT / "requests.json").read_bytes())
    paired = check.paired_requests(old)
    assert [t["id"] for t in paired["tasks"]] == [t["task_id"] for t in paired["order"]]
    assert {k: v for k, v in paired.items() if k not in {"tasks", "order"}} == {
        k: v for k, v in old.items() if k not in {"tasks", "order"}
    }
    originals = [t for t in old["tasks"] if t["id"].startswith("fixed_")]
    assert len(originals) == 3
    for original, fixed, revised in zip(originals, paired["tasks"][::2], paired["tasks"][1::2], strict=True):
        assert original == fixed
        assert fixed["messages"][0] == revised["messages"][0]
        assert revised["messages"][1]["content"] == fixed["messages"][1]["content"] + "\n\n" + check.PROMPT
        assert check.CONTROL not in revised["messages"][1]["content"]


def test_screen_rejects_invalid_constant_in_span_and_repeated_features():
    rng = np.random.default_rng(5)
    index = pd.date_range("2016-01-04", periods=24 * 30, freq="h")
    inputs = {name: pd.Series(rng.uniform(1, 10, len(index)), index=index) for name in ("r", "market")}
    inputs["ext"] = pd.Series(np.repeat(rng.integers(20, 90, 30), 24), index=index)
    bank, earlier = _enriched(inputs), {}

    def screen(ticket, completion, eos=True):
        return check.screen(ticket, completion, eos, inputs, bank, earlier)

    assert not screen("bad", '["add","r"]')["compiled"]
    assert not screen("cut", check.CONTROL, False)["admitted"]
    assert screen("zero", '["sub","r","r"]')["distinct_values"] == 1
    assert "insufficient finite coverage" in screen("flat_scale", '["zscore","ext",2]')["reasons"]
    assert not screen("linear", '["add","r","market"]')["admitted"]
    assert screen("interaction", check.CONTROL)["admitted"]
    repeat = screen("commuted", '["mul",["sub","market",["lag","market",2]],"ext"]')
    assert not repeat["admitted"] and repeat["near_prior_attempts"] == ["interaction"]
    future = pd.Series([np.inf], index=pd.to_datetime(["2017-01-01"]))
    extended = {name: pd.concat([values, future]) for name, values in inputs.items()}
    assert check.screen("control", check.CONTROL, True, extended, bank, {}) == check.screen(
        "control", check.CONTROL, True, inputs, bank, {}
    )


def test_development_counts_truncated_predictions_and_uses_the_same_outages(tmp_path, monkeypatch):
    requests = check.paired_requests(json.loads((check.PILOT / "requests.json").read_bytes()))
    rows = {
        task["id"]: {"messages": task["messages"], "has_external": True, "completion": '"r"', "ended_eos": True}
        for task in requests["tasks"]
    }
    rows["revised_ramps"]["ended_eos"] = False
    (tmp_path / "requests.json").write_text(json.dumps(requests))
    (tmp_path / "generations.json").write_text(json.dumps(rows))
    monkeypatch.setattr(check.gp, "load_receipt", lambda _: (requests, rows))
    monkeypatch.setattr(check.gp, "load_data", lambda *_: ("panel", {"outages": "same issuance"}))

    def evaluate(panel, proposals, external, *, daily_path):
        assert panel == "panel" and external == dict.fromkeys(proposals, "same issuance")
        return proposals

    monkeypatch.setattr(check.ev, "evaluate_german", evaluate)
    check.development(tmp_path, tmp_path, tmp_path)
    scores = json.loads((tmp_path / "scorecard.json").read_bytes())
    assert scores["non_eos_attempts"] == ["revised_ramps"]
    assert list(scores["arms"]["fixed"].values()) == ['"r"'] * 3
    assert list(scores["arms"]["revised"].values()) == ['"r"', "", '"r"']
    rows["revised_ramps"]["messages"] = []
    with pytest.raises(ValueError, match="Fixed-source prompt"):
        check.development(tmp_path, tmp_path, tmp_path)
