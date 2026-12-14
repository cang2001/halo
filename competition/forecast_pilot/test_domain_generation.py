"""Verify paired prompts, first-attempt provenance and raw formula banking without a model."""

import json
from contextlib import contextmanager

import pytest

from competition.forecast_pilot import domain_generation as gen


def test_cell_pairing_frozen_bytes_and_demos(tmp_path):
    path = tmp_path / "requests.json"
    checksum = gen.prepare(path)
    batch, frozen = gen.frozen(path)
    assert checksum == frozen and gen.prepare(path) == checksum
    assert len(batch["tasks"]) == len({row["id"] for row in batch["tasks"]}) == 12
    cells = {(r["kind"], r["arm"], r["seed"]): r for r in batch["tasks"]}
    for domain in ("bike", "concrete", "airfoil"):
        for seed in (17, 83):
            raw = cells[domain, "qwen", seed]["messages"]
            demo = cells[domain, "qwen_demo", seed]["messages"]
            assert demo[0] == raw[0]
            assert demo[1]["content"] == raw[1]["content"] + "\n" + gen.DEMOS
            assert raw == cells[domain, "qwen", 17]["messages"]
    assert batch["sampling"]["n_predict"] == 190
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="freeze"):
        gen.frozen(path)


def test_complete_array_and_slotwise_retention():
    for text in ('["x"] trailing', '{"features":["x"]}', '["x",NaN]', '```json\n["x"]\n```'):
        parsed = gen.parse_slots(text)
        assert not parsed["array_valid"] and parsed["strings"] == []
    parsed = gen.parse_slots('[" sq(x) ",null,"x ** 2","overflow"]')
    assert parsed["array_valid"] and parsed["strings"] == [" sq(x) ", "x ** 2"]
    assert [row["position"] for row in parsed["slots"] if row["error"]] == [2, 4]
    assert gen.parse_slots("[]")["array_valid"]


def fake_row(task, text, ids, settings):
    completion = json.dumps([f"unknown_{task['seed']}", False, "missing ** 2"])
    return {
        **{k: task[k] for k in ("id", "kind", "arm", "format", "seed", "messages_sha256")},
        "rendered_prompt": text,
        "sampling": {**settings, "seed": task["seed"]},
        "native_generation_settings": {**settings, "seed": task["seed"]},
        "completion": completion,
        "input_ids": ids,
        "input_tokens": len(ids),
        "native_tokens_evaluated": len(ids),
        "output_ids": [31],
        "output_tokens": 1,
        "native_tokens_predicted": 2,
        "native_stop": True,
        "context_truncated": False,
        "native_stopping_word": "",
        "stop_reason": "eos",
    }


@pytest.mark.parametrize("failed_call", [2, 12])
def test_interrupted_input_never_reissued_and_bank_replays_slots(tmp_path, monkeypatch, failed_call):
    requests, trace, bank = (tmp_path / name for name in ("requests.json", "generations.json", "qwen-bank.json"))
    gen.prepare(requests)
    monkeypatch.setattr(gen.native, "_runtime_info", lambda *_: {"checkpoint": gen.native.CHECKPOINT, "device": "CPU"})

    @contextmanager
    def server(*_):
        yield "offline-fake", ["--device", "none", "--gpu-layers", "0", "--offline", "--threads", "1"]

    monkeypatch.setattr(gen.native, "_server", server)
    monkeypatch.setattr(gen.native, "_prompt", lambda *_: ("synthetic", [21, 22]))
    calls = []

    def decode(_host, task, text, ids, settings):
        calls.append(task["id"])
        if len(calls) == failed_call:
            raise ConnectionError("synthetic interrupted turn")
        return fake_row(task, text, ids, settings)

    monkeypatch.setattr(gen.native, "_decode", decode)
    with pytest.raises(ConnectionError):
        gen.generate(requests, None, None, trace)
    assert json.loads(trace.read_bytes())["status"] == "interrupted"
    result = gen.generate(requests, None, None, trace, resume=True)
    assert len(calls) == len(set(calls)) == 12 and len(result["rows"]) == 11
    assert result["status"] == "complete_with_missing"
    audit = tmp_path / "slots.json"
    saved = gen.save_bank(requests, trace, bank, audit)
    details = json.loads(audit.read_bytes())["rows"]
    assert [slot["error"] is not None for slot in details["bike/qwen/17"]["slots"]] == [True, True, True]
    assert all(len(runs) == 2 for arm in saved.values() for runs in arm.values())
    failed_domain, failed_arm, failed_seed = calls[failed_call - 1].split("/")
    assert saved[failed_domain][failed_arm][gen.SEEDS.index(int(failed_seed))] == []
    assert saved["concrete"]["qwen"] == [["unknown_17", "missing ** 2"], ["unknown_83", "missing ** 2"]]
    result["rows"][0]["slot_audit"]["strings"][0] = "other"
    trace.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="raw completion"):
        gen.save_bank(requests, trace, bank)
