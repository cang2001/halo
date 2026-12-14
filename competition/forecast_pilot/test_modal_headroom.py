"""Check prompt parity and the one-generating-allocation rule without network access."""

import copy
import hashlib
import json
import runpy
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import pytest

from competition import forecast_pilot
from competition.forecast_pilot.diagnostic_requests import SYSTEM


@pytest.fixture
def runner(monkeypatch):
    modal = Mock()
    modal.is_local.return_value = True
    modal.App.return_value.function.side_effect = lambda **kwargs: lambda f: f
    modal.App.return_value.local_entrypoint.side_effect = lambda: lambda f: f
    monkeypatch.setitem(sys.modules, "modal", modal)
    monkeypatch.delitem(sys.modules, "competition.forecast_pilot.modal_diagnostic", raising=False)
    monkeypatch.delattr(forecast_pilot, "modal_diagnostic", raising=False)
    return runpy.run_path(str(Path(__file__).with_name("modal_headroom.py")))


def test_frozen_static_information_and_common_grammar(runner, tmp_path):
    path = tmp_path / "requests.json"
    digest = runner["prepare"](path)
    assert (
        digest
        == hashlib.sha256(path.read_bytes()).hexdigest()
        == "431071c1579ca714cc805e2eed46c6161a6cbff3623fe9c7a2abc3750e4bb6b3"
    )
    data = json.loads(path.read_bytes())
    assert data["models"] == [
        {
            "hub_id": "Qwen/Qwen3-4B-Instruct-2507",
            "revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
            "label": "july4b",
        }
    ]
    assert data["order"] == [
        {"model": "july4b", "task_id": code, "mode": "hard"}
        for code in ("Aero", "Chems", "Insur", "Mach", "Steel", "Util")
    ]
    assert data["sampling"] == {"do_sample": False, "num_beams": 1, "max_new_tokens": 80, "repetition_penalty": 1.0}
    assert not data["chat_template_kwargs"]["enable_thinking"]
    users = set()
    for t in data["tasks"]:
        system, user = t["messages"]
        assert system == {"role": "system", "content": SYSTEM} and user["role"] == "user" and t["has_external"]
        assert (
            t["messages_sha256"]
            == hashlib.sha256(
                json.dumps(t["messages"], sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
            ).hexdigest()
        )
        users.add(user["content"].replace(f"{runner['INDUSTRIES'][t['id']]} industry ({t['id']})", "industry"))
    assert len(users) == 1
    with pytest.raises(FileExistsError):
        runner["prepare"](path)


class Queue:
    def __init__(self):
        self.permit = None
        self.events = []

    def put(self, value, *, partition=None):
        if partition == "permit":
            self.permit = value
        else:
            self.events.append(copy.deepcopy(value))

    def get(self, *, block, partition):
        assert not block and partition == "permit"
        previous, self.permit = self.permit, None
        return previous

    def get_many(self, n, *, block):
        assert not block
        events, self.events = self.events[:n], self.events[n:]
        return events


def simulate(runner, monkeypatch, tmp_path, eligible, generate_rows):
    main, remote, diagnostic = runner["main"], runner["generate"], runner["diagnostic"]
    main.__globals__["modal"].Queue.ephemeral.side_effect = lambda: nullcontext(Queue())
    eligibility = iter(eligible)

    def preflight(precision):
        ok = next(eligibility)
        info = {
            "dtype": f"torch.{precision}" if ok else None,
            "available_host_ram_bytes": 24 * 2**30,
            "free_cache_bytes": 20 * 2**30,
        }
        if not ok:
            info["error"] = "Missing native BF16"
        return info

    monkeypatch.setattr(diagnostic, "hardware_preflight", preflight)
    monkeypatch.setattr(diagnostic, "torch", Mock(float32="torch.float32"), raising=False)
    model_load = Mock(side_effect=generate_rows)
    monkeypatch.setattr(diagnostic, "run_checkpoint", model_load)
    endpoint = Mock()
    calls, deadlines = [], []

    def spawn(payload, deadline, queue, precision):
        call = Mock(object_id=f"fc-attempt-{len(calls) + 1}")
        call.get.side_effect = lambda **kwargs: remote(payload, deadline, queue, precision)
        calls.append(call)
        deadlines.append(deadline)
        return call

    endpoint.spawn.side_effect = spawn
    monkeypatch.setitem(main.__globals__, "generate", endpoint)
    source, output = tmp_path / "requests.json", tmp_path / "generations.json"
    runner["prepare"](source)
    return lambda **options: main(str(source), str(output), **options), output, model_load, calls, deadlines


def test_retry_only_blank_preflight_then_one_call_per_task(runner, monkeypatch, tmp_path):
    def rows(spec, tasks, order, cache, deadline, progress, output, loads):
        assert spec == runner["MODEL"] and Path(cache).is_dir()
        assert 0 < deadline - time.time() <= 300
        assert [c["task_id"] for c in order] == list(tasks) and all(c["mode"] == "hard" for c in order)
        loads.append({"label": "july4b", "status": "released"})
        for i, cell in enumerate(order):
            row = {"task_id": cell["task_id"], "completion": '"r"' if i else '["abs",', "output_ids": [7]}
            output.append(row)
            progress.put({"row": row})

    main, output, load, calls, deadlines = simulate(runner, monkeypatch, tmp_path, [False, True], rows)
    main()
    trace = json.loads(output.read_bytes())
    assert trace["status"] == "complete" and len(trace["rows"]) == 6
    assert len(calls) == 2 and len(set(deadlines)) == 1
    assert load.call_count == 1
    assert [a["status"] for a in trace["attempts"]] == ["incompatible", "complete"]
    assert trace["attempts"][0]["preflight"]["dtype"] is None
    invalid, *valid = trace["decisions"]
    assert (
        invalid["observed"]
        and invalid["expression"] is None
        and invalid["fallback"] == "baseline"
        and invalid["parse_error"]
    )
    assert all(r["observed"] and r["expression"] == "r" and r["fallback"] is None for r in valid)
    assert trace["rows"][0]["completion"] == '["abs",' and trace["rows"][0]["output_ids"] == [7]
    assert trace["limits"]["execution_seconds"] == 300 and trace["limits"]["wall_seconds"] == 360
    with pytest.raises(FileExistsError):
        main()
    assert len(calls) == 2


def test_three_ineligible_allocations_and_no_model_calls(runner, monkeypatch, tmp_path):
    main, output, load, calls, deadlines = simulate(runner, monkeypatch, tmp_path, [False] * 3, None)
    with pytest.raises(RuntimeError, match="All three"):
        main()
    trace = json.loads(output.read_bytes())
    assert trace["status"] == "hardware_unavailable" and trace["rows"] == []
    assert all(not d["observed"] and d["status"] == "missing" and d["fallback"] is None for d in trace["decisions"])
    assert len(calls) == 3 and len(set(deadlines)) == 1
    load.assert_not_called()


@pytest.mark.parametrize("precision", ["bfloat16", "float32"])
def test_partial_generation_is_retained_and_never_retried(runner, monkeypatch, tmp_path, precision):
    def interrupt(spec, tasks, order, cache, deadline, progress, output, loads, **options):
        assert options == (
            {"dtype": "torch.float32", "minimum_ram_bytes": 22 * 2**30} if precision == "float32" else {}
        )
        progress.put({"model_load": {"label": "july4b", "status": "loaded"}})
        progress.put({"row": {"task_id": "Aero", "completion": '"r"', "output_ids": [7, 9]}})
        raise RuntimeError("interrupted during the next model call")

    main, output, load, calls, _ = simulate(runner, monkeypatch, tmp_path, [True], interrupt)
    with pytest.raises(RuntimeError, match="interrupted during"):
        main(precision=precision)
    trace = json.loads(output.read_bytes())
    assert trace["status"] == "interrupted" and len(calls) == load.call_count == 1
    assert trace["attempts"][0]["preflight"]["dtype"] == f"torch.{precision}"
    assert trace["limits"]["wall_seconds"] == (340 if precision == "float32" else 360)
    assert trace["limits"]["max_attempts"] == (1 if precision == "float32" else 3)
    assert trace["rows"][0]["output_ids"] == [7, 9] and trace["decisions"][0]["observed"]
    assert all(not d["observed"] for d in trace["decisions"][1:])
    calls[0].cancel.assert_called_once_with(terminate_containers=True)


def test_fp32_cohort_imports_matching_preflights_and_refuses_low_ram(runner, monkeypatch, tmp_path):
    main, output, load, calls, _ = simulate(runner, monkeypatch, tmp_path, [], None)
    digest = hashlib.sha256((tmp_path / "requests.json").read_bytes()).hexdigest()
    previous = tmp_path / "prior.json"
    previous.write_text(
        json.dumps(
            {
                "experiment": runner["EXPERIMENT"],
                "requests_sha256": digest,
                "rows": [],
                "model_loads": [],
                "status": "hardware_unavailable",
                "require_bf16": True,
                "attempts": [{"status": "incompatible"}] * 3,
            }
        )
    )
    monkeypatch.setattr(
        runner["diagnostic"],
        "hardware_preflight",
        lambda precision: {
            "dtype": f"torch.{precision}",
            "available_host_ram_bytes": 21 * 2**30,
            "free_cache_bytes": 30 * 2**30,
        },
    )
    with pytest.raises(RuntimeError, match="FP32 allocation failed"):
        main(precision="float32", prior_trace_path=str(previous))
    trace = json.loads(output.read_bytes())
    assert len(calls) == 1 and trace["status"] == "hardware_unavailable"
    assert trace["requested_dtype"] == "torch.float32" and not trace["require_bf16"]
    assert trace["prior_bf16_preflights"]["sha256"] == hashlib.sha256(previous.read_bytes()).hexdigest()
    assert len(trace["prior_bf16_preflights"]["attempts"]) == 3
    load.assert_not_called()


@pytest.mark.parametrize("flag", ["avx2", "amx_bf16"])
def test_hardware_and_verified_loader_use_fp32_on_any_cpu(runner, monkeypatch, tmp_path, flag):
    base = runner["diagnostic"]
    torch = Mock(float32="torch.float32", bfloat16="torch.bfloat16")
    torch.backends.mkldnn.is_available.return_value = True
    torch.backends.mkldnn.enabled = True
    monkeypatch.setattr(base, "torch", torch, raising=False)
    for key, fn in {
        "available_cpu_count": lambda: 16,
        "available_ram": lambda: 24 * 2**30,
        "free_disk_bytes": lambda _: 20 * 2**30,
    }.items():
        monkeypatch.setattr(base, key, fn, raising=False)
    read = Path.read_text
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda self, *args, **kwargs: (
            f"model name : test\nflags : {flag}" if str(self) == "/proc/cpuinfo" else read(self, *args, **kwargs)
        ),
    )
    result = base.hardware_preflight("float32")
    assert result["dtype"] == "torch.float32" and "error" not in result
    assert result["cpu_native_bf16"] == (flag == "amx_bf16")
    model = Mock(dtype=torch.float32, device="cpu")
    weights = Mock(return_value=model)
    finalize = Mock()
    monkeypatch.setattr(base, "from_pretrained_verified", weights, raising=False)
    monkeypatch.setattr(base, "finalize_loaded_model", finalize, raising=False)
    monkeypatch.setattr(base, "AutoTokenizer", Mock(), raising=False)
    monkeypatch.setattr(base, "AutoModelForCausalLM", Mock(), raising=False)
    loads = []
    base.run_checkpoint(
        runner["MODEL"],
        {},
        [],
        str(tmp_path),
        time.time() + 30,
        Queue(),
        [],
        loads,
        dtype=torch.float32,
        minimum_ram_bytes=22 * 2**30,
    )
    assert weights.call_args.kwargs["dtype"] == torch.float32 and weights.call_args.kwargs["device_map"] == "cpu"
    assert weights.call_args.kwargs["revision"] == runner["MODEL"]["revision"]
    finalize.assert_called_once_with(model)
    assert loads[0]["dtype"] == torch.float32 and loads[0]["required_ram_bytes"] == 22 * 2**30


def test_reject_changed_prompt_before_remote_submission(runner, monkeypatch, tmp_path):
    main = runner["main"]
    endpoint = Mock()
    monkeypatch.setitem(main.__globals__, "generate", endpoint)
    source = tmp_path / "requests.json"
    payload = runner["build_requests"]()
    payload["tasks"][0]["messages"][1]["content"] += " extra"
    source.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="differs"):
        main(str(source), str(tmp_path / "out.json"))
    endpoint.spawn.assert_not_called()
    options = main.__globals__["modal"].App.return_value.function.call_args.kwargs
    assert options["memory"] == (24576, 32768) and options["cpu"] == (12, 16) and "gpu" not in options
    assert options["single_use_containers"] and options["max_containers"] == 1 and options["retries"] == 0
