"""Check matched edit-arm requests, untouched plans and prior native-runner compatibility."""

import json
from contextlib import contextmanager
from decimal import Decimal

import pytest

from competition.forecast_pilot import domain_generation as domain
from competition.forecast_pilot import edit_generation as edit


def test_freezes_and_unchanged_prior_prompt_bytes(tmp_path):
    old = tmp_path / "old" / "requests.json"
    assert domain.prepare(old) == "3597724153d5f2f33f03bd2cc0ded87e312da2fac142c09cf90c7b3cb982ab08"
    prepared = tmp_path / "edits" / "requests.json"
    checksum = domain.prepare(prepared, edit.build_requests)
    req, frozen = domain.frozen(prepared, edit.build_requests)
    assert checksum == frozen and checksum != domain.frozen(old)[1]
    cells = {(r["kind"], r["arm"], r["seed"]): r for r in req["tasks"]}
    assert len(cells) == len(req["tasks"]) == 16
    assert req["sampling"]["n_predict"] == 240 and req["sampling"]["temperature"] == 0.7
    for task, names in edit.INPUTS.items():
        for seed in domain.SEEDS:
            add = cells[task, "add", seed]["messages"]
            edited = cells[task, "edit", seed]["messages"]
            assert add[0] == edited[0]
            contexts = [m[1]["content"].rsplit("\n", 1)[0] for m in (add, edited)]
            assert contexts[0] == contexts[1]
            assert json.dumps(names) in contexts[0] and edit.EXAMPLES in contexts[0]
            assert add == cells[task, "add", 17]["messages"]
    assert len(edit.INPUTS["seoul"]) == 19


def test_outer_check_leaves_malformed_actions_for_evaluator():
    for text in ("{", '{"actions":[]}', "```json\n[]\n```", "[NaN]", '["x"] trailing'):
        assert edit.parse_outer(text)["array_valid"] is False
    for text, n in (("[]", 0), ('[["drop","x"],false,{},[],1e999]', 5), ('[{"a":"b","a":"c"}]', 1)):
        assert edit.parse_outer(text) == {"array_valid": True, "action_count": n, "error": None}


def test_long_inputs_variable_cap_and_unmodified_plan_bank(tmp_path, monkeypatch):
    req, trace, bank, audit = (tmp_path / f for f in ("requests.json", "trace.json", "bank.json", "outer.json"))
    domain.prepare(req, edit.build_requests)
    monkeypatch.setattr(
        edit.native, "_runtime_info", lambda *_: {"checkpoint": edit.native.CHECKPOINT, "device": "CPU"}
    )

    @contextmanager
    def server(*_):
        yield "offline-test", ["--device", "none", "--gpu-layers", "0", "--offline", "--threads", "1"]

    monkeypatch.setattr(edit.native, "_server", server)
    monkeypatch.setattr(edit.native, "_prompt", lambda *_: ("synthetic", [1] * 400))
    raw = {
        "bike/add/17": ' [ ["add"," a "], false, {"x":4}, ["other","??"], 1e999 ] ',
        "bike/edit/17": '{"actions":[]}',
        "bike/add/83": "[]",
        "bike/edit/83": '[["drop","x"],["drop","x"]]',
    }
    called = []

    def decode(_host, task, _text, ids, settings):
        assert len(ids) == 400 and settings["n_predict"] == 240
        called.append(task["id"])
        return {"id": task["id"], "completion": raw.get(task["id"], "[]"), "output_tokens": 2, "stop_reason": "eos"}

    def verify(task, row, settings):
        assert task["id"] == row["id"] and settings == edit.SAMPLING

    monkeypatch.setattr(edit.native, "_decode", decode)
    monkeypatch.setattr(edit.native, "_verify_row", verify)
    gen = domain.generate(
        req,
        None,
        None,
        trace,
        build=edit.build_requests,
        input_limit=edit.INPUT_LIMIT,
        parse=edit.parse_outer,
        audit_key="outer_audit",
    )
    assert len(called) == len(set(called)) == len(gen["rows"]) == 16
    assert gen["status"] == "complete" and gen["experiment"] == edit.EXPERIMENT
    edit.save_bank(req, trace, bank, audit)
    result = json.loads(bank.read_text(), parse_float=Decimal)
    actual = json.loads(raw["bike/add/17"], parse_float=Decimal)
    assert result["bike"]["add"] == [actual, []]
    assert result["bike"]["edit"] == [[], [["drop", "x"], ["drop", "x"]]]
    states = json.loads(audit.read_text())["outer_status"]
    assert not states["bike/edit/17"]["array_valid"] and states["bike/add/83"]["array_valid"]
    assert all(len(candidates) == 2 for arms in result.values() for candidates in arms.values())
    with pytest.raises(ValueError, match="distinct"):
        edit.save_bank(req, trace, bank, bank)
