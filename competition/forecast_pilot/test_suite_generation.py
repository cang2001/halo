"""Check per-task diagnostic isolation, source hashes and strict slot handling using synthetic task cards."""

import fcntl
import json
from contextlib import contextmanager

import pytest
from tokenizers.models import WordLevel

from competition.forecast_pilot import suite_generation as suite


@pytest.fixture
def synthetic(monkeypatch):
    cards = {
        name: {
            "title": "Synthetic " + name,
            "description": "Predict a synthetic response.",
            "inputs": {"x": "magnitude, metres", "z": "time, seconds"},
            "unshared": "private-marker",
        }
        for name in suite.TASKS
    }
    monkeypatch.setattr(suite, "CARDS", cards)
    return cards


def test_matched_prompts_and_task_only_residuals(synthetic, tmp_path):
    diagnostic = tmp_path / "diagnostics.json"
    summary = {name: {"upper": "training-residual-" + name + "-only"} for name in suite.TASKS}
    diagnostic.write_bytes(
        (json.dumps({"schema": "suite_training_residuals_v1", "tasks": summary}, indent=2) + "\r\n").encode()
    )
    p, q = (tmp_path / k / "requests.json" for k in suite.ARMS)
    dgst = suite.prepare("qwen", p)
    conditioned = suite.prepare("conditioned", q, diagnostic)
    base, base_hash = suite.domain.frozen(p, suite._builder(p))
    richer, richer_hash = suite.domain.frozen(q, suite._builder(q))
    assert base_hash == dgst and richer_hash == conditioned and base_hash != richer_hash
    assert base["diagnostics"] is None and base["task_cards_sha256"] == richer["task_cards_sha256"]
    assert "private-marker" not in p.read_text() and "private-marker" not in q.read_text()
    assert richer["diagnostics"]["source_sha256"] == suite.native._digest(diagnostic)
    assert richer["diagnostics"]["source_text"].encode() == diagnostic.read_bytes()
    assert len(base["tasks"]) == len(richer["tasks"]) == 20
    assert len({x["id"] for x in base["tasks"]}) == 20
    assert base["sampling"] == richer["sampling"] and base["sampling"]["n_predict"] == 192
    assert [t["seed"] for t in base["tasks"]] == [17] * 10 + [83] * 10
    for raw, annotated in zip(base["tasks"], richer["tasks"], strict=True):
        name = raw["kind"]
        assert (name, raw["seed"]) == (annotated["kind"], annotated["seed"])
        assert raw["messages"][0] == annotated["messages"][0]
        raw_user = raw["messages"][1]["content"]
        user = annotated["messages"][1]["content"]
        assert user.startswith(raw_user + "\n") and summary[name]["upper"] in user
        assert all(s["upper"] not in user for k, s in summary.items() if k != name)
        assert "training-residual-" not in raw_user and "full generic feature library" in raw_user
        assert json.dumps(synthetic[name]["inputs"], separators=(",", ":")) in raw_user
    diagnostic.unlink()
    assert suite.domain.frozen(q, suite._builder(q))[1] == conditioned
    richer["diagnostics"]["source_sha256"] = "0" * 64
    suite.native._save(q, richer)
    q.with_suffix(".sha256").write_text(f"{suite.native._digest(q)}  {q.name}\n")
    with pytest.raises(ValueError, match="freeze"):
        suite.domain.frozen(q, suite._builder(q))


def test_missing_or_extra_conditioning_cannot_read_or_freeze(synthetic, tmp_path):
    with pytest.raises(ValueError):
        suite.prepare("qwen", tmp_path / "requests.json", tmp_path / "nonexistent")
    with pytest.raises(ValueError):
        suite.prepare("conditioned", tmp_path / "requests.json")
    for raw in (None, "{}", json.dumps({"schema": "suite_training_residuals_v1", "tasks": {"auto": {"x": 3}}})):
        with pytest.raises(ValueError):
            suite.build_requests("conditioned", synthetic, raw)
    with pytest.raises(ValueError):
        suite.build_requests("qwen", dict(list(synthetic.items())[1:]))


def test_single_cpu_lease_and_unfiltered_bank(synthetic, tmp_path, monkeypatch):
    d = tmp_path / "generation" / "qwen"
    p, t, b, a = (d / name for name in ("requests.json", "generations.json", "bank.json", "slot-audit.json"))
    suite.prepare("qwen", p)
    with (d.parent / ".suite-native-cpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="CPU server"):
            suite.generate(p, None, None, t)
    prep = {"checkpoint": suite.native.CHECKPOINT, "device": "CPU"}
    monkeypatch.setattr(suite.native, "_runtime_info", lambda *_: prep)

    @contextmanager
    def server(*_):
        yield "offline-fake", ["--device", "none", "--gpu-layers", "0", "--threads", "1", "--offline"]

    monkeypatch.setattr(suite.native, "_server", server)
    monkeypatch.setattr(suite.native, "_prompt", lambda *_: ("synthetic prompt", [1] * 210))

    def decode(_host, task, _text, ids, settings):
        assert len(ids) == 210 and settings == suite.SAMPLING
        value = '["sq(x)",7,"unknown","overflow"]' if task["seed"] == 17 else '{"bad":[]}'
        return {"id": task["id"], "completion": value, "output_tokens": 7, "stop_reason": "eos"}

    monkeypatch.setattr(suite.native, "_decode", decode)
    monkeypatch.setattr(suite.native, "_verify_row", lambda task, row, settings: None)
    full = suite.generate(p, None, None, t)
    assert full["status"] == "complete" and len(full["attempts"]) == 20
    bank = suite.save_bank(p, t, b, a)
    assert all(v == {"qwen": [["sq(x)", "unknown"], []]} for v in bank.values())
    audit = json.loads(a.read_bytes())
    cells = audit["rows"]
    assert audit["bank_sha256"] == suite.native._digest(b) and len(cells) == 20
    assert cells["auto/qwen/83"]["outer_error"]
    flags = [x["error"] is not None for x in cells["auto/qwen/17"]["slots"]]
    assert flags == [False, True, True, True]


def test_token_replay_detects_mismatched_text_or_assets(synthetic, tmp_path, monkeypatch):
    assets = tmp_path / "tokenizer"
    assets.mkdir()
    tokenizer = suite.Tokenizer(WordLevel({"[UNK]": 0, "prompt": 1, "[END]": 2, "answer": 3}, unk_token="[UNK]"))
    tokenizer.add_special_tokens(["[END]"])
    tokenizer.save(str(assets / "tokenizer.json"))
    (assets / "tokenizer_config.json").write_text(json.dumps({"chat_template": "prompt"}))
    (assets / "generation_config.json").write_text(json.dumps({"eos_token_id": 2}))
    monkeypatch.setattr(suite, "TOKENIZER_HASHES", {p.name: suite.native._digest(p) for p in assets.iterdir()})
    requests, trace, output = (tmp_path / name for name in ("requests.json", "generations.json", "check.json"))
    suite.prepare("qwen", requests)
    trace.write_text("{}")
    row = {
        "rendered_prompt": "prompt",
        "input_ids": [1],
        "output_ids": [3, 2],
        "native_tokens_evaluated": 1,
        "native_tokens_predicted": 2,
        "stop_reason": "eos",
        "completion": "answer",
        "native_generation_settings": {"samplers": suite.SAMPLING["samplers"]},
    }
    monkeypatch.setattr(suite.domain, "verified_rows", lambda *args: {"auto/qwen/17": row})
    result = suite.verify_tokens(requests, trace, assets, output)
    assert result["assigned"] == 20 and result["returned"] == 1
    assert result["cells"]["auto/qwen/17"]["last_token_id"] == 2
    row["completion"] = "edited"
    with pytest.raises(ValueError, match="token replay"):
        suite.verify_tokens(requests, trace, assets, output)
    (assets / "generation_config.json").write_text("{}")
    with pytest.raises(ValueError, match="tokenizer files"):
        suite.verify_tokens(requests, trace, assets, output)
