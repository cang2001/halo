"""Freeze six matched industry prompts and obtain one constrained Qwen proposal for each."""

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from competition.forecast_pilot import modal_diagnostic as diagnostic
from competition.forecast_pilot.diagnostic_grammar import parse_expression
from competition.forecast_pilot.diagnostic_requests import MODELS, _messages

EXPERIMENT = "industry_headroom_v1"
APP_NAME = "halo-forecast-pilot-headroom"
EXECUTION_SECONDS, WALL_SECONDS, MAX_ATTEMPTS = 300, 360, 3
FP32_WALL_SECONDS = 340
INDUSTRIES = {
    "Aero": "aerospace",
    "Chems": "chemicals",
    "Insur": "insurance",
    "Mach": "machinery",
    "Steel": "steel",
    "Util": "utilities",
}
LABEL, HUB_ID, REVISION = next(model for model in MODELS if model[0] == "july4b")
MODEL = {"label": LABEL, "hub_id": HUB_ID, "revision": REVISION}

app = modal.App(APP_NAME)
remote_modules = Path("/root/competition/forecast_pilot")
local_modules = Path(__file__).resolve().parent if modal.is_local() else remote_modules
remote_runner = remote_modules / "modal_headroom.py" if __package__ else Path("/root/modal_headroom.py")
image = diagnostic.image.add_local_file(__file__, str(remote_runner)).add_local_file(
    local_modules / "diagnostic_requests.py", str(remote_modules / "diagnostic_requests.py")
)


def build_requests():
    tasks = []
    for code, name in INDUSTRIES.items():
        instruction = (
            f"Design one additional scalar predictor for a Lasso forecast for the {name} industry ({code}). "
            "Industry and market returns are measured in decimal fractions. The market return is the equal-weight "
            "average of the 49 industry portfolio returns. VIX is measured in index points. Its strictly earlier "
            "close may be up to seven calendar days old. The forecast is made after trading session t closes. "
            "Its target is log(1e-12 + mean squared industry return over the next 22 trading sessions, "
            "t+1 through t+22). The baseline predictors log_rv_1, log_rv_5 and log_rv_22 are each "
            "log(1e-12 + mean squared industry return over the named number of sessions ending at t). "
            "Choose from the available input series to design one feature that could improve the baseline forecast."
        )
        messages = _messages(instruction, external=True)
        digest = hashlib.sha256(
            json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        tasks.append(
            {
                "id": code,
                "industry": code,
                "kind": "forecast",
                "has_external": True,
                "messages": messages,
                "messages_sha256": digest,
            }
        )
    return {
        "experiment": EXPERIMENT,
        "models": [dict(MODEL)],
        "tasks": tasks,
        "order": [{"model": LABEL, "task_id": t["id"], "mode": "hard"} for t in tasks],
        "sampling": diagnostic.sampling_settings(),
        "chat_template_kwargs": {"enable_thinking": False},
        "seed": diagnostic.SEED,
    }


def prepare(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(build_requests(), indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(raw)
    return hashlib.sha256(raw).hexdigest()


class ProposalProgress:
    """Add the infix interpretation to the same row that is returned and sent to the client."""

    def __init__(self, progress):
        self.progress = progress

    def put(self, event):
        if "row" in event:
            row = event["row"]
            row["industry"] = row["task_id"]
            try:
                row.update(expression=parse_expression(row["completion"], True), parse_error=None, fallback=None)
            except ValueError as exc:
                row.update(expression=None, parse_error=str(exc), fallback="baseline")
        self.progress.put(event)


@app.function(
    image=image,
    include_source=False,
    cpu=(12.0, 16.0),
    memory=(24576, 32768),
    min_containers=0,
    max_containers=1,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
    timeout=EXECUTION_SECONDS,
    startup_timeout=60,
    retries=0,
    env={
        "HF_HOME": "/tmp/halo-headroom-hf",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "HF_XET_CHUNK_CACHE_SIZE_BYTES": "0",
    },
)
def generate(payload, absolute_deadline, progress, precision="bfloat16"):
    start = time.monotonic()
    deadline = min(absolute_deadline, time.time() + EXECUTION_SECONDS)
    if time.time() >= deadline or progress.get(block=False, partition="permit") is not True:
        raise RuntimeError("The allocation has expired or already consumed its one permit.")
    watchdog = threading.Timer(max(0, deadline - time.time()), os._exit, args=(124,))
    watchdog.daemon = True
    watchdog.start()
    try:
        if payload != build_requests():
            raise ValueError("The input differs from the frozen headroom requests.")
        preflight = diagnostic.hardware_preflight(precision)
        ram_gib = 22 if precision == "float32" else 12
        if (preflight["available_host_ram_bytes"] or 0) < ram_gib * diagnostic.GIB or preflight[
            "free_cache_bytes"
        ] < 12 * diagnostic.GIB:
            preflight.setdefault(
                "error", f"Qwen 4B in {precision} requires {ram_gib} GiB available RAM and 12 GiB scratch."
            )
        progress.put({"preflight": preflight})
        rows, loads = [], []
        if "error" not in preflight:
            tasks = {t["id"]: t for t in payload["tasks"]}
            load_options = (
                {"dtype": diagnostic.torch.float32, "minimum_ram_bytes": 22 * diagnostic.GIB}
                if precision == "float32"
                else {}
            )
            with TemporaryDirectory(prefix="halo-headroom-", dir="/tmp") as cache:
                diagnostic.run_checkpoint(
                    MODEL,
                    tasks,
                    payload["order"],
                    cache,
                    deadline,
                    ProposalProgress(progress),
                    rows,
                    loads,
                    **load_options,
                )
        return {
            "status": "incompatible" if "error" in preflight else "complete",
            "preflight": preflight,
            "rows": rows,
            "model_loads": loads,
            "function_seconds": time.monotonic() - start,
        }
    finally:
        watchdog.cancel()


def one_attempt(payload, deadline, attempt, result, path, precision):
    with modal.Queue.ephemeral() as progress:
        progress.put(True, partition="permit")
        if time.time() >= deadline:
            raise RuntimeError("The shared wall-clock deadline elapsed before the next allocation.")
        call = generate.spawn(payload, deadline, progress, precision)
        attempt.update(call_id=call.object_id, status="running")
        result.update(status="running", call_id=call.object_id)
        diagnostic.save(path, result)
        try:
            while time.time() < deadline:
                previous_count = len(result["rows"])
                diagnostic.drain(progress, result, path)
                if len(result["rows"]) != previous_count:
                    result["decisions"] = decisions(result["rows"])
                    diagnostic.save(path, result)
                try:
                    response = call.get(timeout=max(0, min(2, deadline - time.time())))
                except TimeoutError:
                    continue
                if response["status"] == "incompatible" and (result["rows"] or result["model_loads"]):
                    raise RuntimeError("A preflight rejection conflicts with recorded model activity.")
                attempt.update({k: response[k] for k in ("status", "preflight", "function_seconds")})
                result.update({k: response[k] for k in ("preflight", "model_loads", "rows")})
                result["dtype"] = response["preflight"]["dtype"]
                return response["status"]
            raise RuntimeError("The shared headroom deadline elapsed.")
        except BaseException as exc:
            attempt.update(status="interrupted", error=f"{type(exc).__name__}: {exc}")
            try:
                call.cancel(terminate_containers=True)
            finally:
                diagnostic.drain(progress, result, path)
                attempt["preflight"] = result["preflight"]
            raise


def decisions(rows):
    by_task = {r["task_id"]: r for r in rows}
    return [
        {
            "industry": code,
            "observed": True,
            "status": "parsed" if by_task[code]["expression"] is not None else "parse_failed",
            "expression": by_task[code]["expression"],
            "fallback": by_task[code]["fallback"],
            "parse_error": by_task[code]["parse_error"],
        }
        if code in by_task
        else {
            "industry": code,
            "observed": False,
            "status": "missing",
            "expression": None,
            "fallback": None,
            "parse_error": None,
        }
        for code in INDUSTRIES
    ]


@app.local_entrypoint()
def main(requests_path: str, output_path: str, precision: str = "bfloat16", prior_trace_path: str = ""):
    raw = Path(requests_path).read_bytes()
    payload = json.loads(raw)
    if precision not in {"bfloat16", "float32"}:
        raise ValueError("Choose bfloat16 or float32.")
    wall, attempts = (FP32_WALL_SECONDS, 1) if precision == "float32" else (WALL_SECONDS, MAX_ATTEMPTS)
    if payload != build_requests():
        raise ValueError("The input differs from the frozen headroom requests.")
    digest = hashlib.sha256(raw).hexdigest()
    prior = None
    if prior_trace_path:
        prior_raw = Path(prior_trace_path).read_bytes()
        cohort = json.loads(prior_raw)
        if (
            cohort["experiment"] != EXPERIMENT
            or cohort["requests_sha256"] != digest
            or cohort["rows"]
            or cohort["model_loads"]
            or cohort["status"] != "hardware_unavailable"
            or not cohort["require_bf16"]
        ):
            raise ValueError("A preceding BF16 cohort must match these requests and contain only failed preflights.")
        prior = {
            "sha256": hashlib.sha256(prior_raw).hexdigest(),
            "status": cohort["status"],
            "attempts": cohort["attempts"],
        }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write("{}\n")
    started = time.time()
    deadline = started + wall
    result = {
        "experiment": EXPERIMENT,
        "app": APP_NAME,
        "modal_profile": os.environ.get("MODAL_PROFILE"),
        "status": "starting",
        "requests_sha256": digest,
        "models": payload["models"],
        "image": diagnostic.IMAGE,
        "device": "cpu",
        "dtype": None,
        "requested_dtype": f"torch.{precision}",
        "require_bf16": precision == "bfloat16",
        "prior_bf16_preflights": prior,
        "sampling": payload["sampling"],
        "chat_template_kwargs": payload["chat_template_kwargs"],
        "seed": diagnostic.SEED,
        "limits": {
            "execution_seconds": EXECUTION_SECONDS,
            "wall_seconds": wall,
            "max_attempts": attempts,
            "max_containers": 1,
            "platform_retries": 0,
            "cpu_cores": [12, 16],
            "memory_mib": [24576, 32768],
            "assumed_usd_per_core_hour": 0.0473,
            "assumed_usd_per_gib_hour": 0.008,
            "compute_envelope_usd_at_assumed_rates": (16 * 0.0473 + 32 * 0.008) * wall / 3600,
        },
        "preflight": None,
        "call_id": None,
        "model_loads": [],
        "rows": [],
        "decisions": decisions([]),
        "attempts": [],
        "started_epoch": started,
        "deadline_epoch": deadline,
        "timings": {},
    }
    diagnostic.save(path, result)
    with diagnostic.client_watchdog(path, started, deadline):
        try:
            for i in range(attempts):
                attempt = {"number": i + 1, "status": "starting", "call_id": None}
                result["attempts"].append(attempt)
                result["preflight"] = None
                diagnostic.save(path, result)
                status = one_attempt(payload, deadline, attempt, result, path, precision)
                if status == "complete":
                    if [r["task_id"] for r in result["rows"]] != list(INDUSTRIES):
                        raise RuntimeError("The allocation returned an incomplete set of proposals.")
                    result["status"] = "complete"
                    break
                if status != "incompatible" or result["rows"] or result["model_loads"]:
                    raise RuntimeError("Only a preflight rejection before loading can start another allocation.")
            else:
                result["status"] = "hardware_unavailable"
                if attempts == 1:
                    raise RuntimeError("The FP32 allocation failed preflight before model loading.")
                raise RuntimeError("All three allocated CPUs failed preflight before model loading.")
        except BaseException as exc:
            if result["status"] != "hardware_unavailable":
                result["status"] = "interrupted"
            result["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            result["decisions"] = decisions(result["rows"])
            result["timings"]["client_seconds"] = time.time() - started
            diagnostic.save(path, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", type=Path, required=True)
    sys.stdout.write(prepare(parser.parse_args().prepare) + "\n")
