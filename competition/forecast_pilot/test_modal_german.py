"""Check real-turn provenance, source gating, grammar bounds and the independent process deadline."""

import hashlib
import json
import runpy
import sys
import time
from pathlib import Path
from unittest.mock import Mock

import pytest

from competition import forecast_pilot
from competition.forecast_pilot import german_capacity_inference


@pytest.fixture
def runner(monkeypatch):
    modal = Mock()
    modal.is_local.return_value = True
    modal.App.return_value.function.side_effect = lambda **kwargs: lambda f: f
    modal.App.return_value.local_entrypoint.side_effect = lambda: lambda f: f
    monkeypatch.setitem(sys.modules, "modal", modal)
    monkeypatch.delitem(sys.modules, "competition.forecast_pilot.modal_diagnostic", raising=False)
    monkeypatch.delattr(forecast_pilot, "modal_diagnostic", raising=False)
    return runpy.run_path(str(Path(__file__).with_name("modal_german.py")))


def requests(runner):
    messages = [{"role": "system", "content": "Use the frozen data."}, {"role": "user", "content": "Forecast."}]
    tasks = [
        {"id": "query", "kind": "search_query", "messages": messages},
        {
            "id": "source",
            "kind": "source_choice",
            "messages": messages,
            "search_task_id": "query",
            "choices": [
                {"id": "public", "card": "Public daily source.", "has_external": True},
                {"id": "none", "card": "No external input.", "has_external": False},
            ],
        },
        {"id": "raw", "kind": "forecast", "has_external": False, "messages": messages},
        {"id": "chosen", "kind": "forecast", "source_choice_id": "source", "has_external": True, "messages": messages},
    ]
    return {
        "experiment": runner["EXPERIMENT"],
        "models": [runner["MODEL"]],
        "tasks": tasks,
        "order": [
            {"model": runner["LABEL"], "task_id": t["id"], "mode": m}
            for t, m in zip(tasks, ["search", "source_choice", "hard", "hard"], strict=True)
        ],
    }


def test_digests_and_inference_caps_precede_allocation(runner):
    data = requests(runner)
    raw = json.dumps(data).encode()
    digest = hashlib.sha256(raw).hexdigest()
    assert runner["frozen_requests"](raw, digest) == data
    with pytest.raises(ValueError, match="SHA-256"):
        runner["frozen_requests"](raw + b" ", digest)
    data["tasks"][3]["source_choice_id"] = "unfrozen-source"
    raw = json.dumps(data).encode()
    with pytest.raises(ValueError, match="preceding source"):
        runner["frozen_requests"](raw, hashlib.sha256(raw).hexdigest())
    settings = runner["app"].function.call_args.kwargs
    assert settings["timeout"] == 480 and runner["WALL_SECONDS"] == 540
    assert settings["retries"] == 0 and settings["max_containers"] == 1 and "gpu" not in settings
    assert settings["cpu"] == (12.0, 16.0) and settings["memory"] == (24576, 32768)


def test_source_mask_only_admits_exact_frozen_identifiers_and_real_eos(runner):
    tokenizer = Mock(eos_token_id=0, all_special_ids=[0])
    tokenizer.encode.side_effect = lambda text, **_: list(text.encode("ascii"))
    tokenizer.decode.side_effect = lambda ids, **_: bytes(ids).decode("ascii")
    mask = runner["choice_tokens"](tokenizer, 2, ["a", "ab", "b"])
    prompt = [1, 2]
    assert mask(0, prompt) == [ord('"')]
    assert mask(0, prompt + list(b'"')) == [ord("a"), ord("b")]
    assert mask(0, prompt + list(b'"a')) == [ord('"'), ord("b")]
    assert mask(0, prompt + list(b'"a"')) == [0]
    with pytest.raises(ValueError, match="differs"):
        mask(0, prompt + list(b'"c'))


def test_capacity_routes_one_h100_and_keeps_failed_cells_visible(runner, monkeypatch):
    monkeypatch.setenv(runner["CAPACITY_ENV"], "1")
    scope = runpy.run_path(str(Path(__file__).with_name("modal_german.py")))
    limits = scope["app"].function.call_args.kwargs
    assert limits["gpu"] == "H100" and limits["timeout"] == 435 and limits["retries"] == 0
    assert limits["max_containers"] == 1 and limits["memory"] == (49152, 65536)
    assert limits["env"][scope["CAPACITY_ENV"]] == "1"
    remote = scope["generate"]
    models = [
        {"label": label, "hub_id": hub, "revision": rev} for label, hub, rev in scope["german_capacity_models"].MODEL_SPECS
    ]
    task = {"id": "proposal", "kind": "forecast", "has_external": True, "messages": []}
    order = [{"model": m["label"], "mode": "hard", "task_id": task["id"]} for m in models]
    data = {
        "experiment": scope["german_capacity_models"].EXPERIMENT,
        "models": models,
        "tasks": [task],
        "order": order,
    }
    monkeypatch.setitem(remote.__globals__, "frozen_requests", lambda *_: data)

    def stage(specs, root, deadline, progress, journal):
        for spec in specs:
            failed = spec == specs[1]
            if failed:
                journal.append({**spec, "status": "failed", "exit_code": 1})
            yield spec, None if failed else root / spec["revision"]

    monkeypatch.setitem(remote.__globals__, "snapshots", stage)
    diagnostic = scope["diagnostic"]
    monkeypatch.setattr(diagnostic, "torch", Mock(bfloat16="bf16"), raising=False)
    monkeypatch.setattr(diagnostic, "h100_preflight", lambda: {"device": "cuda:0", "dtype": "torch.bfloat16"})

    def checkpoint(spec, tasks, entries, cache, deadline, progress, rows, loads, **options):
        loads.append({**spec, "status": "loading", "device": "cuda:0"})
        assert options["decoder"].native == scope["german_capacity_models"].native_generation(spec["label"])
        assert options["gpu_snapshot"].name == spec["revision"]
        if spec == models[3]:
            raise ValueError("unavailable architecture")
        rows.append({**entries[0], "finish_reason": "eos"})
        loads[-1]["status"] = "released"

    monkeypatch.setattr(diagnostic, "run_checkpoint", checkpoint)
    queue = Mock()
    queue.get.return_value = True
    result = remote(b"fixture", "checked", time.time() + 15, queue)
    assert [m["status"] for m in result["model_loads"]] == ["released", "failed", "released", "failed", "released"]
    assert result["model_loads"][1]["stage"] == "download"
    assert (
        result["model_loads"][3]["stage"] == "load" and "unavailable architecture" in result["model_loads"][3]["error"]
    )
    assert scope["completion_status"](result, order, True) == "complete_with_failures"
    result["rows"].reverse()
    assert scope["completion_status"](result, order, True) is None


def test_prefetch_stops_after_consumer_and_removes_released_scratch(monkeypatch, tmp_path):
    specs = [{"label": name, "hub_id": "public/" + name, "revision": name * 40} for name in ("a", "b", "c")]
    processes = []

    def popen(command, **kwargs):
        cache = Path(command[-1])
        model_id, revision = command[-3:-1]
        target = cache / ("models--" + model_id.replace("/", "--")) / "snapshots" / revision
        target.mkdir(parents=True)
        (cache / "transfer.json").write_text('{"status":"downloaded","shard_count":2}')
        proc = Mock()
        proc.poll.return_value = None
        proc.wait.return_value = 0
        processes.append(proc)
        return proc

    monkeypatch.setattr(german_capacity_inference.subprocess, "Popen", popen)
    journal = []
    stream = german_capacity_inference.snapshots(specs, tmp_path, time.time() + 10, Mock(), journal)
    assert next(stream)[0] == specs[0] and len(processes) == 2
    assert next(stream)[0] == specs[1] and len(processes) == 3 and not (tmp_path / "a").exists()
    stream.close()
    processes[2].kill.assert_called_once()
    assert [d["status"] for d in journal] == ["downloaded", "downloaded", "stopped"]


@pytest.mark.parametrize("choice", ['"public"', '"none"'])
def test_search_actual_record_then_choice_conditions_only_bound_formula(runner, monkeypatch, choice):
    data = requests(runner)
    turns = runner["GermanTurns"]
    submitted = []
    completions = iter(["dataset\nsearch", choice, '"r"', '"ext"' if choice == '"public"' else '"r"'])

    def decode(model, tokenizer, spec, inputs, mode, deadline, **kwargs):
        submitted.append((inputs, mode, kwargs))
        return {"completion": next(completions), "ended_eos": True}

    monkeypatch.setattr(runner["diagnostic"], "decode", decode)
    hit = {"title": "A title", "url": "https://doi.org/example", "id": "example", "unused": "private-field"}
    retrieve = Mock(return_value={"query": "dataset search", "status": "ok", "results": [hit]})
    callback = turns(retrieve)
    rows = [
        callback(None, None, runner["MODEL"], task, order["mode"], 123)
        for task, order in zip(data["tasks"], data["order"], strict=True)
    ]
    retrieve.assert_called_once_with("dataset search")
    search, selected, baseline, dependent = rows
    assert search["completion"] == "dataset\nsearch" and search["retrieval"]["results"] == [hit]
    assert (
        "A title" in selected["messages"][1]["content"] and "private-field" not in selected["messages"][1]["content"]
    )
    assert selected["selected_source"]["id"] == json.loads(choice)
    assert baseline["messages"] == data["tasks"][2]["messages"] and baseline["expression"] == "r"
    assert dependent["selected_source"] == selected["selected_source"]
    assert dependent["has_external"] == (choice == '"public"')
    assert dependent["expression"] == ("ext" if dependent["has_external"] else "r")
    assert "Selected source card" in dependent["messages"][1]["content"]
    assert [r["max_new_tokens"] for r in rows] == [24, 32, 80, 80]
    assert callable(submitted[1][2]["allowed_tokens"])


def test_supervisor_stops_stalled_client_and_preserves_received_rows_once(runner, tmp_path, monkeypatch):
    supervise = runner["supervise"]
    data = requests(runner)
    source, output = tmp_path / "requests.json", tmp_path / "generations.json"
    raw = json.dumps(data).encode()
    digest = hashlib.sha256(raw).hexdigest()
    source.write_bytes(raw)
    process = Mock(pid=1234)
    process.poll.return_value = None

    def wait(timeout=None):
        if timeout is not None:
            assert 0 < timeout <= 540
            snapshot = json.loads(output.read_bytes())
            snapshot.update(status="running", rows=[{"task_id": "query", "output_ids": [85, 86]}])
            output.write_text(json.dumps(snapshot))
            raise runner["subprocess"].TimeoutExpired("test", timeout)

    process.wait.side_effect = wait
    popen = Mock(return_value=process)
    kill = Mock()
    lookup = Mock(return_value="pilanci-78609\n")
    monkeypatch.setattr(runner["subprocess"], "check_output", lookup)
    monkeypatch.setattr(runner["subprocess"], "Popen", popen)
    monkeypatch.setattr(runner["os"], "killpg", kill)
    monkeypatch.setenv("MODAL_PROFILE", "personal-test-profile")
    monkeypatch.setenv("MODAL_TOKEN_ID", "test-id")
    monkeypatch.setenv("MODAL_OAUTH_CLIENT_ID", "test-client")
    with pytest.raises(runner["subprocess"].TimeoutExpired):
        supervise(source, output, digest)
    kill.assert_called_once_with(1234, runner["signal"].SIGKILL)
    trace = json.loads(output.read_bytes())
    assert trace["status"] == "interrupted" and trace["rows"][0]["output_ids"] == [85, 86]
    command = popen.call_args.args[0]
    env = popen.call_args.kwargs["env"]
    assert command[command.index("--profile") + 1] == env["MODAL_PROFILE"] == trace["modal_profile"] == "pilanci-78609"
    assert trace["modal_workspace"] == "pilanci-78609" and lookup.call_args.kwargs["env"] == env
    assert "MODAL_TOKEN_ID" not in env and "MODAL_OAUTH_CLIENT_ID" not in env
    assert trace["requests_sha256"] == digest
    with pytest.raises(FileExistsError):
        supervise(source, output, digest)
    lookup.return_value = "a-different-workspace\n"
    with pytest.raises(ValueError, match="Expected Modal workspace"):
        supervise(source, tmp_path / "mismatch.json", digest)
    assert popen.call_count == 1 and popen.call_args.kwargs["start_new_session"]


def test_one_verified_load_for_all_turns_and_retrieval_failure_is_recorded(runner, monkeypatch):
    data = requests(runner)
    raw = json.dumps(data).encode()
    queue = Mock()
    queue.get.side_effect = [True, None]
    check = runner["diagnostic"]
    monkeypatch.setattr(check, "torch", Mock(float32="torch.float32"), raising=False)
    monkeypatch.setattr(
        check, "hardware_preflight", lambda precision: {"device": "cpu", "dtype": f"torch.{precision}"}
    )
    retrieve = Mock(side_effect=OSError("query service unavailable"))
    monkeypatch.setitem(runner["generate"].__globals__, "search_public_datasets", retrieve)
    completions = iter(["search phrase", '"none"', '"r"', '"market"'])

    def decode(model, tokenizer, spec, task, mode, deadline, **settings):
        return {
            "model": spec["label"],
            "task_id": task["id"],
            "mode": mode,
            "finish_reason": "eos",
            "ended_eos": True,
            "completion": next(completions),
            "input_ids": [1],
            "output_ids": [2, 3],
        }

    def checkpoint(spec, tasks, entries, cache, deadline, journal, rows, loads, *, decoder, dtype, minimum_ram_bytes):
        assert dtype == "torch.float32" and minimum_ram_bytes == 22 * 2**30
        assert Path(cache).is_dir() and 0 < deadline - time.time() < 61
        for entry in entries:
            row = decoder(None, None, spec, tasks[entry["task_id"]], entry["mode"], deadline)
            rows.append(row)
            journal.put({"row": row})
        loads.append({"label": spec["label"], "status": "released"})
        journal.put({"model_load": loads[0]})

    monkeypatch.setattr(check, "decode", decode)
    load = Mock(side_effect=checkpoint)
    monkeypatch.setattr(check, "run_checkpoint", load)
    generate = runner["generate"]
    args = (raw, hashlib.sha256(raw).hexdigest(), time.time() + 60, queue)
    reply = generate(*args)
    assert runner["full_receipt"](reply, data["order"])
    assert reply["rows"][0]["retrieval"]["status"] == "retrieval_error"
    assert reply["rows"][1]["selected_source"]["id"] == "none"
    assert not reply["rows"][3]["has_external"] and reply["rows"][3]["expression"] == "market"
    assert all(row["output_ids"] == [2, 3] for row in reply["rows"])
    assert len(queue.put.call_args_list) == 6
    with pytest.raises(RuntimeError, match="permit"):
        generate(*args)
    assert load.call_count == retrieve.call_count == 1
