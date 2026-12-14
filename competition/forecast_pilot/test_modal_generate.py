"""Exercise the paired formula-generation protocol without a Modal allocation."""

import copy
import hashlib
import json
import runpy
import sys
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.fixture
def runner(monkeypatch):
    modal = Mock()
    modal.is_local.return_value = True
    modal.App.return_value.function.side_effect = lambda **kwargs: lambda f: f
    modal.App.return_value.local_entrypoint.side_effect = lambda: lambda f: f
    monkeypatch.setitem(sys.modules, "modal", modal)
    monkeypatch.setenv("FORECAST_PILOT_DEVICE", "cpu")
    return runpy.run_path(str(Path(__file__).with_name("modal_generate.py")))


def requests():
    tasks = []
    for industry in ("Chips", "Rtail"):
        for arm in ("raw", "web"):
            for interface in ("infix", "typed"):
                identity = f"{industry}/{arm}/{interface}"
                tasks.append(
                    {
                        "id": identity,
                        "industry": industry,
                        "arm": arm,
                        "interface": interface,
                        "seed": 31,
                        "system": identity,
                        "prompt": "Design a feature",
                        "source_prompt": industry,
                    }
                )
    return {
        "experiment": "formula_validity_v2",
        "tasks": tasks,
        "catalog": [{"symbol": "VIX", "title": "Volatility", "url": "https://example.org/vix.csv"}],
    }


def test_matched_sources_and_first_valid_choice(runner, monkeypatch):
    payload = requests()
    runner["validate_requests"](payload)
    calls = []
    inputs_to_validator = []
    saved = []

    def turn(model, tokenizer, kind, seed, messages, cap, deadline):
        calls.append((kind, seed, cap))
        if kind == "source":
            completion = '{"symbol":"VIX"}' if messages[1]["content"] == "Chips" else "unlisted"
        elif kind == "features":
            completion = "initially-valid" if messages[0]["content"].endswith("infix") else "syntax-error"
        else:
            assert messages[-2]["role"] == "assistant"
            assert messages[-2]["content"] in ("initially-valid", "syntax-error")
            if messages[-2]["content"] == "initially-valid":
                completion = '{"keep":1}'  # A malformed acknowledgment still freezes the first valid proposal.
            else:
                assert "invalid argument" in messages[-1]["content"]
                completion = "repaired" if messages[0]["content"].startswith("Chips") else "syntax-error"
        return {"kind": kind, "seed": seed, "messages": messages, "completion": completion}

    def validate(reply, interface, has_external):
        inputs_to_validator.append((reply, interface, has_external))
        valid = reply in ("initially-valid", "repaired")
        features = [{"name": "x", "formula": "r", "rationale": reply}] if valid else []
        return {"valid": valid, "features": features, "error": None if valid else "invalid argument"}

    generate = runner["generate_proposals"]
    monkeypatch.setitem(generate.__globals__, "generate_turn", turn)
    monkeypatch.setitem(generate.__globals__, "check_proposal", validate)
    queue = Mock()
    queue.put.side_effect = lambda event: saved.append(copy.deepcopy(event["task"]))
    rows = generate(payload, None, None, 0, queue)
    assert Counter(calls) == {("source", 10031, 48): 2, ("features", 31, 512): 8, ("repair", 32, 512): 8}
    assert len({row["source_call_id"] for row in rows if row["arm"] == "web"}) == 2
    assert len([row for row in saved if row["turns"][-1]["kind"] == "features" and row["selected"] is None]) == 8
    assert sum(external for _, _, external in inputs_to_validator) == 3
    for row in rows:
        source = row["source_record"]
        expected_source = payload["catalog"][0] if (row["industry"], row["arm"]) == ("Chips", "web") else None
        assert source == expected_source
        first, second = row["turns"][-2:]
        assert first["call_id"] == f"{row['id']}/features"
        assert second["call_id"] == f"{row['id']}/repair"
        assert second["messages"][:2] == first["messages"]
        if first["validation"]["valid"]:
            assert row["selected"] == "first"
            assert second["validation"] == {"kind": "keep", "valid": False}
            assert json.loads(row["completion"])["features"][0]["rationale"] == "initially-valid"
        elif second["validation"]["valid"]:
            assert row["selected"] == "second"
            assert json.loads(row["completion"])["features"][0]["rationale"] == "repaired"
        else:
            assert row["selected"] == "baseline" and row["completion"] is None


def test_reject_unmatched_seed_and_source_prompt(runner):
    payload = requests()
    payload["tasks"][0]["seed"] += 1
    with pytest.raises(ValueError, match="common, explicit seed"):
        runner["validate_requests"](payload)
    payload = requests()
    payload["tasks"][-1]["source_prompt"] += " extra"
    with pytest.raises(ValueError, match="same source prompt"):
        runner["validate_requests"](payload)


def test_original_protocol_still_makes_independent_source_calls(runner, monkeypatch):
    payload = requests()
    del payload["experiment"]
    for task in payload["tasks"]:
        del task["interface"]
    runner["validate_requests"](payload)
    calls = []

    def turn(model, tokenizer, kind, seed, messages, cap, deadline):
        calls.append(kind)
        return {"kind": kind, "completion": '{"symbol":"VIX"}' if kind == "source" else "original reply"}

    generate = runner["generate_proposals"]
    monkeypatch.setitem(generate.__globals__, "generate_turn", turn)
    rows = generate(payload, None, None, 0, Mock())
    assert Counter(calls) == {"source": 4, "features": 8}
    assert all(row["completion"] == "original reply" and "selected" not in row for row in rows)


@pytest.mark.parametrize(
    ("flag", "mkldnn", "enabled", "require", "rejected"),
    [
        ("avx2", True, True, "1", True),
        ("amx_bf16", False, True, "1", True),
        ("avx512_bf16", True, False, "1", True),
        ("avx512_bf16", True, True, "1", False),
        ("avx2", True, True, "0", False),
    ],
)
def test_cpu_bf16_preflight_persists_before_hub_access(
    runner, monkeypatch, tmp_path, flag, mkldnn, enabled, require, rejected
):
    monkeypatch.setenv("FORECAST_PILOT_REQUIRE_BF16", require)
    loaded = runpy.run_path(str(Path(__file__).with_name("modal_generate.py")))
    assert loaded["modal"].App.return_value.function.call_args.kwargs["env"]["FORECAST_PILOT_REQUIRE_BF16"] == require
    remote = loaded["generate"]
    g = remote.__globals__
    torch = Mock(bfloat16="torch.bfloat16", float32="torch.float32")
    torch.backends.mkldnn.is_available.return_value = mkldnn
    torch.backends.mkldnn.enabled = enabled
    torch.get_num_threads.return_value = 16
    torch.get_num_interop_threads.return_value = 1
    tokenizer = Mock()
    tokenizer.from_pretrained.side_effect = RuntimeError("mock Hub access")
    weights = Mock()
    proposals = Mock()
    for key, value in {
        "torch": torch,
        "available_cpu_count": lambda: 16,
        "available_host_ram_bytes": lambda: 32 * 2**30,
        "free_disk_bytes": lambda _: 32 * 2**30,
        "AutoTokenizer": tokenizer,
        "from_pretrained_verified": weights,
        "generate_proposals": proposals,
    }.items():
        monkeypatch.setitem(g, key, value)

    original_read = Path.read_text

    def read_text(path, *args, **kwargs):
        if path.as_posix() == "/proc/cpuinfo":
            return f"model name : test CPU\nflags : {flag}\n"
        if path.as_posix() == "/sys/fs/cgroup/memory.max":
            return "max"
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    events = []
    queue = Mock()
    queue.put.side_effect = events.append
    queue.get_many.side_effect = lambda n, block: [events.pop(0) for _ in range(min(n, len(events)))]
    loaded["modal"].Queue.ephemeral.return_value = nullcontext(queue)
    endpoint = Mock()
    call = endpoint.with_options.return_value.spawn.return_value
    call.object_id = "mock-call"
    call.get.side_effect = lambda timeout: remote(requests(), time.time() + 5, queue)
    monkeypatch.setitem(g, "generate", endpoint)
    input_file = tmp_path / "requests.json"
    input_file.write_text(json.dumps(requests()))
    output_file = tmp_path / "cohort.json"
    with pytest.raises(RuntimeError, match="Native BF16 required" if rejected else "mock Hub access"):
        loaded["main"](str(input_file), str(output_file))
    saved = json.loads(output_file.read_text())
    assert saved["status"] == "interrupted" and saved["tasks"] == []
    assert saved["require_bf16"] == (require == "1")
    execution, wall = (1500, 1620) if require == "1" else (1800, 1920)
    assert saved["limits"] == {"execution_seconds": execution, "wall_seconds": wall}
    assert saved["deadline_epoch"] - saved["started_epoch"] == wall
    endpoint.with_options.assert_called_once_with(timeout=execution)
    hardware = saved["preflight"]
    assert hardware["cpu_native_bf16"] == (flag != "avx2")
    assert hardware["mkldnn_available"] is mkldnn and hardware["mkldnn_enabled"] is enabled
    if rejected:
        tokenizer.from_pretrained.assert_not_called()
        assert hardware["error"] in saved["error"]
    else:
        tokenizer.from_pretrained.assert_called_once()
        assert "error" not in hardware
    weights.assert_not_called()
    proposals.assert_not_called()


def selective_requests():
    tasks = []
    for original in requests()["tasks"]:
        task = {key: original[key] for key in ("id", "industry", "arm", "interface", "seed")}
        task.update(
            initial_messages=[{"role": "system", "content": "Frozen system"}, {"role": "user", "content": task["id"]}],
            initial_completion="Original first reply " + task["id"],
            source_symbol="VIX" if task["arm"] == "web" else None,
            repair_feedback="Fix the invalid slot for " + task["id"],
        )
        tasks.append(task)
    return {
        "experiment": "selective_formula_repair_v3",
        "reference_requests_sha256": "1" * 64,
        "reference_generations_sha256": "2" * 64,
        "tasks": tasks,
    }


@pytest.mark.parametrize("completed", [3, 8])
def test_selective_replay_saves_only_requested_calls(runner, monkeypatch, tmp_path, completed):
    monkeypatch.setenv("FORECAST_PILOT_REQUIRE_BF16", "1")
    module = runpy.run_path(str(Path(__file__).with_name("modal_generate.py")))
    source = selective_requests()
    calls = []
    events = []
    queue = Mock()
    queue.put.side_effect = events.append
    queue.get_many.side_effect = lambda n, block: [events.pop(0) for _ in range(min(n, len(events)))]
    module["modal"].Queue.ephemeral.return_value = nullcontext(queue)
    proposals = module["generate_proposals"]

    def turn(model, tokenizer, kind, seed, messages, cap, deadline):
        if len(calls) == completed:
            raise RuntimeError("mock interruption")
        calls.append((kind, seed, messages, cap))
        return {"kind": kind, "seed": seed, "messages": messages, "completion": "real call mock"}

    def run_replay(timeout):
        preflight = {"preflight": {"device": "cpu", "dtype": "torch.bfloat16"}, "dtype": "torch.bfloat16"}
        queue.put(preflight)
        return {**preflight, "tasks": proposals(source, None, None, 0, queue), "timings": {}}

    endpoint = Mock()
    call = endpoint.with_options.return_value.spawn.return_value
    call.object_id = "mock-repair"
    call.get.side_effect = run_replay
    monkeypatch.setitem(proposals.__globals__, "generate_turn", turn)
    monkeypatch.setitem(proposals.__globals__, "generate", endpoint)
    input_file = tmp_path / "requests.json"
    output_file = tmp_path / "trace.json"
    input_file.write_text(json.dumps(source))
    if completed < 8:
        with pytest.raises(RuntimeError, match="mock interruption"):
            module["main"](str(input_file), str(output_file))
        call.cancel.assert_called_once_with(terminate_containers=True)
    else:
        module["main"](str(input_file), str(output_file))
        call.cancel.assert_not_called()
    trace = json.loads(output_file.read_bytes())
    assert trace["status"] == ("complete" if completed == 8 else "interrupted")
    assert trace["experiment"] == source["experiment"] and trace["require_bf16"]
    assert trace["dtype"] == trace["preflight"]["dtype"] == "torch.bfloat16"
    assert trace["requests_sha256"] == hashlib.sha256(input_file.read_bytes()).hexdigest()
    assert all(trace[key] == source[key] for key in ("reference_requests_sha256", "reference_generations_sha256"))
    assert trace["sampling"] == {
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": 20,
        "do_sample": True,
        "max_new_tokens": 512,
    }
    assert trace["limits"] == {"execution_seconds": 780, "wall_seconds": 900}
    assert trace["deadline_epoch"] - trace["started_epoch"] == 900
    endpoint.with_options.assert_called_once_with(timeout=780)
    assert len(calls) == len(trace["tasks"]) == completed
    for generated, item, actual in zip(trace["tasks"], source["tasks"][:completed], calls, strict=True):
        assert generated["source_symbol"] == item["source_symbol"]
        assert generated["id"] == item["id"] and len(generated["turns"]) == 1
        assert generated["turns"][0]["call_id"] == f"{item['id']}/selective_repair"
        assert actual == (
            "selective_repair",
            item["seed"] + 1,
            [
                *item["initial_messages"],
                {"role": "assistant", "content": item["initial_completion"]},
                {"role": "user", "content": item["repair_feedback"]},
            ],
            512,
        )


def test_selective_rejects_extra_turns_missing_provenance_and_wrong_device(runner, monkeypatch):
    source = selective_requests()
    source["tasks"][0]["initial_messages"].append({"role": "assistant", "content": "previous whole-set repair"})
    with pytest.raises(ValueError, match="original system and user messages"):
        runner["validate_requests"](source)
    source = selective_requests()
    del source["reference_generations_sha256"]
    with pytest.raises(ValueError, match="reference_generations_sha256"):
        runner["validate_requests"](source)
    limits = runner["execution_limits"]
    monkeypatch.setitem(limits.__globals__, "REQUIRE_BF16", False)
    with pytest.raises(ValueError, match="REQUIRE_BF16=1"):
        limits(source["experiment"])
    monkeypatch.setitem(limits.__globals__, "DEVICE", "h100")
    with pytest.raises(ValueError, match="DEVICE=cpu"):
        limits(source["experiment"])
