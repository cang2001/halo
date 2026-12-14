"""Exercise the model and decoder comparison with mock CPU inference and a local progress queue."""

import copy
import hashlib
import json
import runpy
import sys
import time
import weakref
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


@pytest.fixture
def runner(monkeypatch):
    modal = Mock()
    modal.is_local.return_value = True
    modal.App.return_value.function.side_effect = lambda **kwargs: lambda f: f
    modal.App.return_value.local_entrypoint.side_effect = lambda: lambda f: f
    monkeypatch.setitem(sys.modules, "modal", modal)
    return runpy.run_path(str(Path(__file__).with_name("modal_diagnostic.py")))


def requests():
    models = [
        {"label": label, "hub_id": "Qwen/" + name, "revision": c * 40}
        for label, name, c in (
            ("april4b", "Qwen3-4B", "a"),
            ("april8b", "Qwen3-8B", "b"),
            ("july4b", "Qwen3-4B-Instruct-2507", "c"),
        )
    ]
    task = {
        "id": "relative-magnitude",
        "kind": "translation",
        "has_external": False,
        "messages": [
            {"role": "system", "content": "Use one expression."},
            {"role": "user", "content": "Compute |r−m|."},
        ],
    }
    order = [{"model": m["label"], "task_id": task["id"], "mode": mode} for m in models for mode in ("hard", "free")]
    return {
        "experiment": "capacity_format_v1",
        "max_new_tokens": 80,
        "models": models,
        "tasks": [task],
        "order": order,
    }


def test_validates_complete_frozen_order(runner):
    validate = runner["validate_requests"]
    payload = requests()
    validate(payload)
    payload["order"][1], payload["order"][2] = payload["order"][2], payload["order"][1]
    with pytest.raises(ValueError, match="grouped"):
        validate(payload)
    payload = requests()
    payload["order"].pop()
    with pytest.raises(ValueError, match="both decoders"):
        validate(payload)
    payload = requests()
    payload["models"][0]["revision"] = "main"
    with pytest.raises(ValueError, match="full Hub revision"):
        validate(payload)


def test_matched_decoding_and_real_termination(runner, monkeypatch):
    class Inputs(dict):
        def to(self, device):
            assert device == "cpu"
            return self

    decode = runner["decode"]
    torch = Mock(inference_mode=nullcontext)
    factory = Mock()
    monkeypatch.setitem(decode.__globals__, "torch", torch)
    monkeypatch.setitem(decode.__globals__, "make_allowed_tokens", factory)
    tokenizer = Mock(pad_token_id=7, eos_token_id=9)
    prompt_ids = [45, 13]
    tokenizer.apply_chat_template.return_value = Inputs(input_ids=np.array([prompt_ids]))
    tokenizer.decode.return_value = "  raw []\n"
    spec, task = requests()["models"][0], requests()["tasks"][0]
    messages = task["messages"]
    modes = ["free", "hard", "free"]
    outputs = [[2] * 80, [2] * 79 + [8], [3]]
    model = Mock(device="cpu", generation_config=SimpleNamespace(eos_token_id=[9, 8]))
    model.generate.side_effect = [np.array([prompt_ids + ids]) for ids in outputs]
    rows = [decode(model, tokenizer, spec, task, mode, time.time() + 120) for mode in modes]

    digest = hashlib.sha256(
        json.dumps(messages, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()
    for mode, ids, row, render, invocation, decoding in zip(
        modes,
        outputs,
        rows,
        tokenizer.apply_chat_template.call_args_list,
        model.generate.call_args_list,
        tokenizer.decode.call_args_list,
        strict=True,
    ):
        assert render.args == (messages,)
        assert render.kwargs == {
            "tokenize": True,
            "return_dict": True,
            "return_tensors": "pt",
            "add_generation_prompt": True,
            "enable_thinking": False,
        }
        assert row["input_ids"] == prompt_ids and row["input_tokens"] == len(prompt_ids)
        assert row["messages_sha256"] == digest
        assert row["output_ids"] == ids and row["output_tokens"] == len(ids)
        assert row["seed"] == 0 and row["completion"] == "  raw []\n"
        assert row["eos_token_ids"] == [9, 8]
        assert decoding.args == (ids,) and decoding.kwargs == {
            "skip_special_tokens": True,
            "clean_up_tokenization_spaces": False,
        }
        options = invocation.kwargs
        assert {k: options[k] for k in runner["sampling_settings"]()} == {
            "do_sample": False,
            "num_beams": 1,
            "repetition_penalty": 1.0,
            "max_new_tokens": 80,
        }
        assert options["forced_eos_token_id"] is None
        if mode == "hard":
            assert options["prefix_allowed_tokens_fn"] is factory.return_value
        else:
            assert "prefix_allowed_tokens_fn" not in options
    factory.assert_called_once_with(tokenizer, len(prompt_ids), False)
    assert [(r["ended_eos"], r["truncated"], r["finish_reason"]) for r in rows] == [
        (False, True, "length"),
        (True, False, "eos"),
        (False, True, "time_limit"),
    ]


def test_native_recipient_header_is_verified_and_excluded_from_completion(runner, monkeypatch):
    decode = runner["decode"]
    monkeypatch.setitem(decode.__globals__, "torch", Mock(inference_mode=nullcontext))
    monkeypatch.setitem(decode.__globals__, "make_allowed_tokens", Mock())
    tokenizer = Mock(eos_token_id=7, pad_token_id=0)
    user_prompt = "model's actual system and user turns<|start|>assistant"
    prefill = " to=user<|message|>"
    tokenizer.apply_chat_template.side_effect = [user_prompt, user_prompt + prefill + "<|eot|>"]
    tokenizer.return_value.to.return_value = {"input_ids": np.array([[1, 2, 3, 4]])}
    tokenizer.decode.return_value = '"r"'
    model = Mock(generation_config=SimpleNamespace(eos_token_id=[7, 8]), device="cuda:0")
    model.generate.return_value = np.array([[1, 2, 3, 4, 5, 7]])
    spec, task = requests()["models"][0], requests()["tasks"][0]
    kwargs = {"reasoning_strength": "low"}
    row = decode(model, tokenizer, spec, task, "hard", time.time() + 15, native=(kwargs, prefill))
    tokenizer.assert_called_once_with(user_prompt + prefill, add_special_tokens=False, return_tensors="pt")
    assert row["rendered_prompt"] == user_prompt + prefill
    assert row["chat_template_kwargs"] == kwargs and row["assistant_prefill"] == prefill
    assert row["output_ids"] == [5, 7] and row["ended_eos"]
    native_turn = tokenizer.apply_chat_template.call_args.args[0][-1]
    assert native_turn == {"role": "assistant", "recipient": "user", "content": ""}
    tokenizer.apply_chat_template.side_effect = [user_prompt, "different template"]
    with pytest.raises(ValueError, match="recipient header"):
        decode(model, tokenizer, spec, task, "hard", time.time() + 15, native=(kwargs, prefill))
    assert model.generate.call_count == 1


def test_single_gpu_preflight_and_native_composite_local_load(runner, monkeypatch, tmp_path):
    fn = runner["run_checkpoint"]
    scope = fn.__globals__
    torch = Mock(bfloat16="bf16")
    torch.cuda.device_count.return_value = 1
    torch.cuda.get_device_name.return_value = "NVIDIA H100 80GB HBM3"
    torch.cuda.get_device_capability.return_value = (9, 0)
    torch.cuda.is_bf16_supported.return_value = True
    torch.cuda.mem_get_info.return_value = (78 * 2**30, 80 * 2**30)
    torch.cuda.max_memory_reserved.return_value = 42
    model = Mock(device="cuda:0", dtype="bf16", config=SimpleNamespace(model_type="gemma4"))
    model.parameters.side_effect = lambda: iter([Mock(device="cuda:0", dtype="bf16")])
    native_class, config = object(), SimpleNamespace(audio_config=object())
    loader = Mock(return_value=model)
    resolver = Mock(return_value=native_class)
    finalized = Mock()
    for key, value in {
        "torch": torch,
        "available_ram": lambda: 46 * 2**30,
        "free_disk_bytes": lambda _: 450 * 2**30,
        "AutoConfig": Mock(from_pretrained=Mock(return_value=config)),
        "AutoTokenizer": Mock(),
        "AutoModelForCausalLM": object(),
        "from_pretrained_verified": loader,
        "resolve_auto_model_class": resolver,
        "finalize_loaded_model": finalized,
    }.items():
        monkeypatch.setitem(scope, key, value)
    assert runner["h100_preflight"]()["dtype"] == "torch.bfloat16"
    torch.cuda.get_device_name.return_value = "NVIDIA L4"
    assert runner["h100_preflight"]()["error"]
    spec = {"label": "gemma", "hub_id": "google/test", "revision": "a" * 40}
    snapshot = tmp_path / spec["revision"]
    snapshot.mkdir()
    (snapshot / "model.safetensors").write_bytes(b"mock weights")
    rows, loads = [], []
    fn(spec, {}, [], tmp_path, time.time() + 20, Progress(), rows, loads, gpu_snapshot=snapshot)
    resolver.assert_called_once_with(config)
    assert loader.call_args.args == (native_class, str(snapshot))
    assert loader.call_args.kwargs["local_files_only"] and loader.call_args.kwargs["excuse_task_head"] is False
    assert loader.call_args.kwargs["device_map"] == "cuda:0"
    assert loader.call_args.kwargs["attn_implementation"]["audio_config"] == "eager"
    assert loader.call_args.kwargs["attn_implementation"]["text_config"] == "sdpa"
    finalized.assert_called_once_with(model)
    torch.cuda.empty_cache.assert_called_once()
    assert loads[0]["status"] == "released" and loads[0]["parameter_devices"] == ["cuda:0"]


class Progress:
    def __init__(self):
        self.permit = True
        self.events = []

    def put(self, value, partition=None):
        if partition == "permit":
            self.permit = value
        else:
            self.events.append(copy.deepcopy(value))

    def get(self, *, partition, block):
        assert partition == "permit" and not block
        permit, self.permit = self.permit, None
        return permit

    def get_many(self, count, *, block):
        assert not block
        events, self.events = self.events[:count], self.events[count:]
        return events


def test_releases_verified_checkpoints_and_scratch_in_order(runner, monkeypatch):
    remote = runner["generate"]
    scope = remote.__globals__
    payload = requests()
    specs = {m["hub_id"]: m for m in payload["models"]}
    receipts, finalized, caches = [], [], []

    class CpuModel:
        device = "cpu"
        dtype = "torch.bfloat16"

        def eval(self):
            pass

    def load(model_class, hub_id, **options):
        assert model_class == "AutoModelForCausalLM"
        assert all(ref() is None for ref in receipts)
        assert all(not p.exists() for p in caches)
        assert options["revision"] == specs[hub_id]["revision"]
        assert options["token"] is False and options["trust_remote_code"] is False
        assert options["dtype"] == CpuModel.dtype and options["device_map"] == "cpu"
        cache = Path(options["cache_dir"])
        assert cache.is_dir()
        caches.append(cache)
        model = CpuModel()
        model.name = hub_id
        receipts.append(weakref.ref(model))
        return model

    def decode(model, tokenizer, spec, task, mode, deadline):
        assert model.name == spec["hub_id"]
        return {"model": spec["label"], "task_id": task["id"], "mode": mode, "finish_reason": "eos"}

    for k, v in {
        "hardware_preflight": lambda: {"dtype": "torch.bfloat16"},
        "available_ram": lambda: 30 * 2**30,
        "free_disk_bytes": lambda _: 25 * 2**30,
        "torch": SimpleNamespace(bfloat16=CpuModel.dtype),
        "AutoTokenizer": Mock(),
        "AutoModelForCausalLM": "AutoModelForCausalLM",
        "from_pretrained_verified": load,
        "finalize_loaded_model": lambda m: finalized.append(m.name),
        "decode": decode,
    }.items():
        monkeypatch.setitem(scope, k, v)
    queue = Progress()
    response = remote(payload, time.time() + 60, queue)
    assert finalized == [m["hub_id"] for m in payload["models"]]
    assert all(ref() is None for ref in receipts) and all(not p.exists() for p in caches)
    assert [m["status"] for m in response["model_loads"]] == ["released"] * 3
    assert [e["model_load"]["status"] for e in queue.events if "model_load" in e] == [
        "loading",
        "loaded",
        "released",
    ] * 3
    assert [e["row"] for e in queue.events if "row" in e] == response["rows"]
    assert [{k: r[k] for k in ("model", "task_id", "mode")} for r in response["rows"]] == payload["order"]
    with pytest.raises(RuntimeError, match="already started"):
        remote(payload, time.time() + 60, queue)


@pytest.mark.parametrize(("flag", "enabled"), [("avx2", True), ("amx_bf16", False)])
def test_incompatible_preflight_precedes_weights(runner, monkeypatch, flag, enabled):
    remote = runner["generate"]
    scope = remote.__globals__
    torch = Mock()
    torch.backends.mkldnn.is_available.return_value = True
    torch.backends.mkldnn.enabled = enabled
    torch.get_num_threads.return_value = 12
    torch.get_num_interop_threads.return_value = 1
    load = Mock()
    original = Path.read_text

    def cpuinfo(path, *args, **kwargs):
        if str(path) == "/proc/cpuinfo":
            return f"model name : CPU\nflags : {flag}\n"
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", cpuinfo)
    for k, v in {
        "torch": torch,
        "available_cpu_count": lambda: 12,
        "available_ram": lambda: 24 * 2**30,
        "free_disk_bytes": lambda _: 24 * 2**30,
        "run_checkpoint": load,
    }.items():
        monkeypatch.setitem(scope, k, v)
    queue = Progress()
    with pytest.raises(RuntimeError, match="BF16"):
        remote(requests(), time.time() + 60, queue)
    load.assert_not_called()
    preflight = queue.events[0]["preflight"]
    assert preflight["dtype"] is None and preflight["error"]
    assert preflight["cpu_native_bf16"] == (flag == "amx_bf16")
    assert preflight["mkldnn_enabled"] == enabled


def test_small_cache_stops_before_download(runner, monkeypatch, tmp_path):
    run = runner["run_checkpoint"]
    monkeypatch.setitem(run.__globals__, "available_ram", lambda: 24 * 2**30)
    monkeypatch.setitem(run.__globals__, "free_disk_bytes", lambda _: 19 * 2**30)
    tokenizer = Mock()
    monkeypatch.setitem(run.__globals__, "AutoTokenizer", tokenizer)
    queue = Progress()
    with pytest.raises(RuntimeError, match="Insufficient RAM or scratch"):
        run(requests()["models"][1], {}, [], str(tmp_path), time.time() + 60, queue, [], [])
    tokenizer.from_pretrained.assert_not_called()
    assert queue.events[0]["model_load"]["required_bytes"] == 20 * 2**30


def test_interrupt_retains_partial_output_and_prevents_rerun(runner, monkeypatch, tmp_path):
    main = runner["main"]
    scope = main.__globals__
    queue = Progress()
    scope["modal"].Queue.ephemeral.return_value = nullcontext(queue)
    source = tmp_path / "requests.json"
    source.write_text(json.dumps(requests()), encoding="utf-8")
    output = tmp_path / "generations.json"
    endpoint = Mock()
    call = endpoint.spawn.return_value
    call.object_id = "mock-call"

    def partial(timeout):
        assert timeout <= 2
        queue.put({"preflight": {"dtype": "torch.bfloat16"}})
        queue.put({"row": {"model": "april4b", "mode": "free"}})
        raise RuntimeError("mock interruption")

    call.get.side_effect = partial
    monkeypatch.setitem(scope, "generate", endpoint)
    registered = scope["modal"].App.return_value.function.call_args.kwargs
    assert registered["timeout"] == 14 * 60 and registered["retries"] == 0
    assert registered["max_containers"] == 1 and "gpu" not in registered
    assert registered["cpu"] == (12, 16) and registered["memory"] == (24576, 32768)
    with pytest.raises(RuntimeError, match="mock interruption"):
        main(str(source), str(output))
    result = json.loads(output.read_bytes())
    assert result["limits"] == {"execution_seconds": 840, "wall_seconds": 960}
    assert result["requests_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert result["status"] == "interrupted" and result["call_id"] == "mock-call"
    assert result["dtype"] == "torch.bfloat16" and result["rows"] == [{"model": "april4b", "mode": "free"}]
    assert "mock interruption" in result["error"] and result["timings"]["client_seconds"] >= 0
    call.cancel.assert_called_once_with(terminate_containers=True)
    with pytest.raises(FileExistsError):
        main(str(source), str(output))
    endpoint.spawn.assert_called_once()


def test_client_watchdog_marks_last_complete_snapshot(runner, monkeypatch, tmp_path):
    watchdog = runner["client_watchdog"]
    timer = Mock()
    terminate = Mock()
    monkeypatch.setattr(runner["threading"], "Timer", timer)
    monkeypatch.setattr(runner["os"], "_exit", terminate)
    output = tmp_path / "trace.json"
    started = time.time()
    runner["save"](output, {"status": "running", "rows": [{"task_id": "completed-first"}], "timings": {}})
    with watchdog(output, started, started + 960):
        delay, expire = timer.call_args.args
        assert 959 < delay <= 960
        expire()
    trace = json.loads(output.read_bytes())
    assert trace["status"] == "interrupted" and trace["rows"] == [{"task_id": "completed-first"}]
    terminate.assert_called_once_with(124)
    timer.return_value.cancel.assert_called_once()
