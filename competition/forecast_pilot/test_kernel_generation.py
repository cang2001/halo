"""Test matched prompts, formatting scores and preservation of the first local inference attempt."""

import json
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

import pytest

from competition.forecast_pilot import kernel_generation as gen

RECORDS = Path(__file__).parent / "results/beijing-kernels"


def requests():
    return gen.build_requests(
        {"station": "synthetic", "forecast_origin": "end of D-1"}, json.loads((RECORDS / "catalog.json").read_bytes())
    )


def test_forecast_and_format_match_seeds_context_ordered_gold():
    batch = requests()
    assert len({t["id"] for t in batch["tasks"]}) == len(batch["tasks"]) == 22
    for seed in gen.FORECAST_SEEDS:
        pair = [t for t in batch["tasks"] if t["kind"] == "forecast" and t["seed"] == seed]
        assert {t["arm"] for t in pair} == set(gen.ARMS) and len(pair) == 2
        for t in pair:
            assert gen._canonical(batch["task_card"]) in t["messages"][-1]["content"]
            assert gen._canonical(batch["catalog"]) in t["messages"][-1]["content"]
            assert t["expected"] is None and t["format"] == "document"
    for arm in gen.ARMS:
        for seed in gen.FORMAT_SEEDS:
            a, b = [t for t in batch["tasks"] if (t["kind"], t["arm"], t["seed"]) == ("format", arm, seed)]
            assert {a["format"], b["format"]} == {"simple", "document"}
            assert a["messages"][1]["content"].rsplit("\n", 1)[0] == b["messages"][1]["content"].rsplit("\n", 1)[0]
            assert a["expected"] == b["expected"]
            for t in (a, b):
                gold = t["expected"] if t["format"] == "simple" else {"version": 2, "features": t["expected"]}
                assert gen._canonical(gold) not in t["messages"][1]["content"]
                out = gen.check_answer(t, gen._canonical(gold), batch["catalog"])
                assert out["json_syntax"] and out["outer_shape"] and out["valid"] and out["faithful"]


def test_syntax_schema_semantic_and_ordered_fidelity_are_distinct():
    r = requests()
    t = next(t for t in r["tasks"] if t["kind"] == "format" and t["format"] == "document" and t["arm"] == "selection")
    specs = t["expected"]

    def check(text):
        return gen.check_answer(t, text, r["catalog"])

    assert not check("prefix " + json.dumps(specs))["json_syntax"]
    assert check(json.dumps(specs))["json_syntax"] and not check(json.dumps(specs))["outer_shape"]
    duplicate = '{"version":2,"version":2,"features":' + json.dumps(specs) + "}"
    assert check(duplicate)["json_syntax"] and not check(duplicate)["outer_shape"]
    bad = json.dumps({"version": 2, "features": [specs[0]] * 3})
    assert check(bad)["outer_shape"] and not check(bad)["valid"]
    reversed_ = check(json.dumps({"version": 2, "features": specs[::-1]}))
    assert reversed_["valid"] and not reversed_["faithful"]


def test_referencing_catalog_kernel_is_legal_in_construction_without_meeting_novelty_request():
    r = requests()
    t = next(t for t in r["tasks"] if t["kind"] == "forecast" and t["arm"] == "construction")
    ids = [["ref", name] for name in ("pm_low", "peak_memory", "pressure_rain")]
    s = gen.check_answer(t, json.dumps({"version": 2, "features": ids}), r["catalog"])
    assert s["valid"] and not s["new_kernel"] and s["faithful"] is None
    ids[2] = ["kernel", ["laplace", ["rain", "dew"], 0.5], 50]
    s = gen.check_answer(t, json.dumps({"version": 2, "features": ids}), r["catalog"])
    assert s["valid"] and s["new_kernel"]


def test_exact_chat_template_and_native_input_ids(monkeypatch):
    msgs = gen._messages("A synthetic test")
    expected = (
        "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs) + "<|im_start|>assistant\n"
    )

    def fake(_, endpoint, payload):
        if endpoint == "/apply-template":
            return {"prompt": expected}
        assert payload == {"content": expected, "add_special": False, "parse_special": True}
        return {"tokens": [151644, 42]}

    monkeypatch.setattr(gen, "_get", fake)
    assert gen._prompt("local", msgs) == (expected, [151644, 42])
    monkeypatch.setattr(gen, "_get", lambda *args: {"prompt": expected + "unexpected"})
    with pytest.raises(ValueError, match="Qwen Instruct"):
        gen._prompt("local", msgs)


def test_exploratory_meaning_requires_original_container_matches_order_and_keeps_strict_results(tmp_path, monkeypatch):
    req = requests()
    tasks = [t for t in req["tasks"] if t["kind"] == "format" and t["arm"] == "selection"]
    rows, strict_cells = [], {}
    for t in tasks:
        expanded = [req["catalog"][ref[1]] for ref in t["expected"]]
        if t["seed"] == gen.FORMAT_SEEDS[1]:
            expanded.reverse()
        body = json.dumps(expanded if t["format"] == "simple" else {"version": 2, "features": expanded})
        if t["seed"] == gen.FORMAT_SEEDS[2]:
            body = "```json\n" + body + "\n```"
        rows.append({"id": t["id"], "completion": body})
        strict_cells[t["id"]] = gen.check_answer(t, body, req["catalog"])
    rp, tp, sp = (tmp_path / f"{name}.json" for name in ("requests", "native", "strict"))
    gen._save(rp, req)
    gen._save(tp, {"rows": rows})
    gen._save(sp, {"requests_sha256": gen._digest(rp), "trace_sha256": gen._digest(tp), "cells": strict_cells})
    original = sp.read_bytes()
    monkeypatch.setattr(gen, "_verify_row", lambda *args: None)
    readout = gen.format_meanings(rp, tp, sp, tmp_path / "meaning.json")
    assert sp.read_bytes() == original
    for fmt in ("simple", "document"):
        counts = readout["groups"][f"selection/{fmt}"]
        assert counts["strict_faithful"] == 0 and counts["expanded_meaning_equivalent"] == 1
        assert counts["eligible_json_and_outer_shape"] == 2 and counts["expanded_grammar_valid"] == 2
    assert len(readout["strict_vs_expanded_discrepancies"]) == 2


def test_interrupted_and_invalid_first_attempts_are_never_retried(tmp_path, monkeypatch):
    req = requests()
    p = tmp_path / "requests.json"
    gen._save(p, req)
    output = tmp_path / "generations.json"
    machine = {"checkpoint": gen.CHECKPOINT}
    monkeypatch.setattr(gen, "_runtime_info", lambda *args: machine)

    @contextmanager
    def server(model, runtime, log):
        log.write_text("synthetic")
        yield "local", ["test-cpu"]

    monkeypatch.setattr(gen, "_server", server)
    monkeypatch.setattr(gen, "_prompt", lambda *_: ("chat", [151644, 9]))
    calls = []

    def decode(host, task, text, ids):
        calls.append(task["id"])
        if len(calls) == 2:
            raise OSError("simulated interruption after dispatch")
        return {"id": task["id"], "stop_reason": "eos", "output_tokens": 2, "completion": "invalid text"}

    monkeypatch.setattr(gen, "_decode", decode)
    monkeypatch.setattr(gen, "_verify_row", lambda *_: None)
    with pytest.raises(OSError):
        gen.generate(p, None, None, output)
    first = json.loads(output.read_bytes())
    assert first["status"] == "interrupted" and [a["status"] for a in first["attempts"]] == ["returned", "started"]
    result = gen.generate(p, None, None, output, resume=True)
    assert (
        len(calls) == len(set(calls)) == 22
        and result["status"] == "complete_with_missing"
        and len(result["rows"]) == 21
    )
    report = gen.audit(p, output, tmp_path / "audit.json")
    assert report["cells"][calls[0]]["returned"] and not report["cells"][calls[0]]["valid"]
    assert report["cells"][calls[1]] == {"returned": False, "started": True}
    assert sum(g["assigned"] for g in report["groups"].values()) == 22
    with pytest.raises(FileExistsError):
        gen.generate(p, None, None, output)
    changed = deepcopy(req)
    changed["tasks"][0]["messages"][-1]["content"] += " extra"
    gen._save(p, changed)
    with pytest.raises(ValueError, match="frozen builder"):
        gen._requests(p)
