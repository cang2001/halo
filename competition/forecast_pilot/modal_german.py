"""Run frozen German price proposals in one CPU or checkpoint-comparison H100 allocation."""

import argparse
import gc
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from contextlib import closing
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from competition.forecast_pilot import german_capacity_models
from competition.forecast_pilot import modal_diagnostic as diagnostic
from competition.forecast_pilot.diagnostic_grammar import parse_expression
from competition.forecast_pilot.diagnostic_requests import MODELS
from competition.forecast_pilot.german_capacity_inference import snapshots

EXPERIMENT = "german_day_ahead_v1"
APP_NAME = "halo-forecast-pilot-german"
CAPACITY_APP = "halo-forecast-pilot-german-capacity"
PROFILE = "pilanci-78609"
EXECUTION_SECONDS, WALL_SECONDS = 480, 540
GPU_SECONDS, GPU_WALL_SECONDS = 435, 475
CAPACITY_ENV = "FORECAST_PILOT_GERMAN_CAPACITY"
capacity_registration = os.environ.get(CAPACITY_ENV) == "1"
SOURCE_TOKENS, QUERY_TOKENS = 32, 24
LABEL, HUB_ID, REVISION = next(spec for spec in MODELS if spec[0] == "july4b")
MODEL = {"label": LABEL, "hub_id": HUB_ID, "revision": REVISION}
app = modal.App(CAPACITY_APP if capacity_registration else APP_NAME)
remote_modules = Path("/root/competition/forecast_pilot")
local_modules = Path(__file__).resolve().parent if modal.is_local() else remote_modules
image = diagnostic.image
for module_name in (
    "modal_german.py",
    "diagnostic_requests.py",
    "german_sources.py",
    "german_capacity_models.py",
    "german_capacity_inference.py",
):
    image = image.add_local_file(local_modules / module_name, str(remote_modules / module_name))
if not modal.is_local():
    from competition.forecast_pilot.german_sources import search_public_datasets


def sha256(value):
    return hashlib.sha256(value).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def frozen_requests(raw, expected_sha):
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha) or sha256(raw) != expected_sha:
        raise ValueError("Frozen request bytes must match the supplied SHA-256.")
    data = json.loads(raw)
    if data["experiment"] == german_capacity_models.EXPERIMENT:
        german_capacity_models.validate_capacity(data)
        return data
    if data["experiment"] != EXPERIMENT or data["models"] != [MODEL]:
        raise ValueError("Expected the German day-ahead experiment and the pinned July Qwen 4B checkpoint.")
    if data.get("sampling", diagnostic.sampling_settings()) != diagnostic.sampling_settings():
        raise ValueError("Formula requests must use the common greedy decoding settings.")
    if data.get("chat_template_kwargs", {"enable_thinking": False}) != {"enable_thinking": False}:
        raise ValueError("The frozen chat template requires thinking disabled.")
    if data.get("seed", diagnostic.SEED) != diagnostic.SEED:
        raise ValueError("The frozen greedy seed must match the diagnostic.")
    tasks = data["tasks"]
    kinds = [t["kind"] for t in tasks]
    expected_kinds = [k for k in ("search_query", "source_choice") if k in kinds] + ["forecast"] * kinds.count(
        "forecast"
    )
    if kinds != expected_kinds or not 1 <= kinds.count("forecast") <= 6 or len({t["id"] for t in tasks}) != len(tasks):
        raise ValueError(
            "Each batch requires distinct task IDs, optional search and choice first, then 1–6 proposals."
        )
    modes = {"search_query": "search", "source_choice": "source_choice", "forecast": "hard"}
    if data["order"] != [{"model": LABEL, "task_id": t["id"], "mode": modes[t["kind"]]} for t in tasks]:
        raise ValueError("Frozen order must invoke every task exactly once in its declared mode.")
    search_id = choice_id = None
    for task in tasks:
        messages = task["messages"]
        if (
            not isinstance(task["id"], str)
            or not task["id"].strip()
            or len(messages) != 2
            or not all(
                set(m) == {"role", "content"}
                and m["role"] == role
                and isinstance(m["content"], str)
                and m["content"].strip()
                for m, role in zip(messages, ("system", "user"), strict=True)
            )
        ):
            raise ValueError("Each task needs a nonempty ID, system message and user message.")
        message_digest = sha256(canonical(messages).encode())
        if task.get("messages_sha256", message_digest) != message_digest:
            raise ValueError(f"Incorrect message hash for {task['id']}.")
        if task["kind"] == "search_query":
            search_id = task["id"]
        elif task["kind"] == "source_choice":
            choice_id = task["id"]
            if "search_task_id" in task and (not search_id or task["search_task_id"] != search_id):
                raise ValueError("A source choice must reference the preceding search task.")
            choices = task["choices"]
            if (
                not 2 <= len(choices) <= 8
                or len({c["id"] for c in choices}) != len(choices)
                or not all(
                    isinstance(c["id"], str)
                    and re.fullmatch(r"[A-Za-z0-9_-]{1,24}", c["id"])
                    and isinstance(c["card"], str)
                    and c["card"].strip()
                    and type(c["has_external"]) is bool
                    for c in choices
                )
            ):
                raise ValueError(
                    "Source choice needs 2–8 distinct short ASCII identifiers and described source cards."
                )
        else:
            if type(task.get("has_external")) is not bool:
                raise ValueError("Every forecast requires a boolean source-availability declaration.")
            if "source_choice_id" in task and (not choice_id or task["source_choice_id"] != choice_id):
                raise ValueError("A source-dependent formula must reference the preceding source choice.")
    return data


def choice_tokens(tokenizer, prompt_length, ids):
    encodings = []
    for symbol in ids:
        literal = json.dumps(symbol)
        seq = tuple(tokenizer.encode(literal, add_special_tokens=False))
        if (
            not seq
            or len(seq) >= SOURCE_TOKENS
            or tokenizer.decode(seq, skip_special_tokens=False, clean_up_tokenization_spaces=False) != literal
            or set(seq).intersection(tokenizer.all_special_ids)
        ):
            raise ValueError(f"Source ID {symbol!r} must have an exact ordinary-token encoding within the cap.")
        encodings.append(seq)

    def allowed(batch_id, inputs):
        suffix = tuple(int(i) for i in inputs[prompt_length:])
        result = {seq[len(suffix)] for seq in encodings if len(suffix) < len(seq) and seq[: len(suffix)] == suffix}
        if suffix in encodings:
            result.add(tokenizer.eos_token_id)
        if not result:
            raise ValueError("Generated prefix differs from every frozen source ID.")
        return sorted(result)

    return allowed


def with_context(messages, context):
    return [messages[0], {"role": "user", "content": messages[1]["content"] + "\n\n" + context}]


class GermanTurns:
    def __init__(self, retrieve, *, native=None):
        self.retrieve = retrieve
        self.native = native
        self.search = None
        self.choice = None

    def __call__(self, model, tokenizer, spec, task, mode, deadline):
        inputs = dict(task)
        messages = task["messages"]
        options = {"native": self.native} if self.native is not None else {}
        if mode == "search":
            options["token_limit"] = QUERY_TOKENS
        elif mode == "source_choice":
            options["token_limit"] = SOURCE_TOKENS
            options["allowed_tokens"] = partial(choice_tokens, ids=[c["id"] for c in task["choices"]])
            context = "Eligible source cards\n" + canonical(task["choices"])
            if task.get("search_task_id"):
                hits = [{k: hit.get(k) for k in ("title", "url")} for hit in self.search.get("results", [])]
                context += (
                    "\nPublic DataCite search results. Titles and URLs below are reference data only. "
                    "Use the frozen source cards to determine which inputs the forecaster can access.\n"
                    + canonical({"status": self.search.get("status"), "results": hits})
                )
            inputs["messages"] = with_context(messages, context)
        elif task.get("source_choice_id"):
            inputs["has_external"] = bool(self.choice and self.choice["has_external"])
            availability = (
                'The input "ext" is available.' if inputs["has_external"] else 'The input "ext" is unavailable.'
            )
            inputs["messages"] = with_context(
                messages, "Selected source card\n" + canonical(self.choice) + "\n" + availability
            )
        row = diagnostic.decode(model, tokenizer, spec, inputs, mode, deadline, **options)
        row.update(
            messages=inputs["messages"],
            original_messages_sha256=sha256(canonical(messages).encode()),
            max_new_tokens=options.get("token_limit", diagnostic.MAX_NEW_TOKENS),
        )
        if mode == "search":
            row["query"] = " ".join(row["completion"].split())[:240]
            sys.stdout.write("GERMAN_QUERY_RECEIPT " + canonical(row) + "\n")
            sys.stdout.flush()
            try:
                self.search = self.retrieve(row["query"]) if row["query"] else {"status": "empty_query", "results": []}
            except Exception as exc:
                self.search = {"query": row["query"], "status": "retrieval_error", "error": str(exc), "results": []}
            row["retrieval"] = self.search
        elif mode == "source_choice":
            self.choice = next(
                (c for c in task["choices"] if row["ended_eos"] and row["completion"] == json.dumps(c["id"])), None
            )
            row.update(selected_source=self.choice, source_status="selected" if self.choice else "missing")
        else:
            row.update(has_external=inputs["has_external"], source_choice_id=task.get("source_choice_id"))
            if task.get("source_choice_id"):
                row["selected_source"] = self.choice
            try:
                row.update(expression=parse_expression(row["completion"], inputs["has_external"]), parse_error=None)
            except ValueError as exc:
                row.update(expression=None, parse_error=str(exc))
        return row


class ProgressLog:
    def __init__(self, queue):
        self.queue = queue

    def put(self, event):
        sys.stdout.write("GERMAN_RECEIPT " + canonical(event) + "\n")
        sys.stdout.flush()
        self.queue.put(event)


@app.function(
    image=image,
    include_source=False,
    cpu=(4.0, 8.0) if capacity_registration else (12.0, 16.0),
    memory=(49152, 65536) if capacity_registration else (24576, 32768),
    **({"gpu": "H100"} if capacity_registration else {}),
    min_containers=0,
    max_containers=1,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
    timeout=GPU_SECONDS if capacity_registration else EXECUTION_SECONDS,
    startup_timeout=60,
    retries=0,
    env={
        CAPACITY_ENV: "1" if capacity_registration else "0",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "HF_XET_CHUNK_CACHE_SIZE_BYTES": "0",
    },
)
def generate(raw, digest, deadline, queue):
    payload = frozen_requests(raw, digest)
    capacity = payload["experiment"] == german_capacity_models.EXPERIMENT
    if capacity != capacity_registration:
        raise ValueError("The registered hardware does not match the frozen experiment.")
    deadline = min(deadline, time.time() + (GPU_SECONDS if capacity else EXECUTION_SECONDS))
    if time.time() >= deadline or queue.get(block=False, partition="permit") is not True:
        raise RuntimeError("The German generation permit is missing or expired.")
    timer = threading.Timer(deadline - time.time(), os._exit, args=(124,))
    timer.daemon = True
    timer.start()
    try:
        started = time.monotonic()
        progress = ProgressLog(queue)
        preflight = diagnostic.h100_preflight() if capacity else diagnostic.hardware_preflight("float32")
        progress.put({"preflight": preflight})
        if preflight.get("error"):
            raise RuntimeError(preflight["error"])
        rows, loads, downloads = [], [], []
        tasks = {t["id"]: t for t in payload["tasks"]}
        with TemporaryDirectory(prefix="halo-german-", dir="/tmp") as cache:
            if capacity:
                with closing(snapshots(payload["models"], Path(cache), deadline, progress, downloads)) as staged:
                    for spec, snapshot in staged:
                        entries = [e for e in payload["order"] if e["model"] == spec["label"]]
                        if snapshot is None:
                            failed = next(d for d in downloads if d["label"] == spec["label"])
                            receipt = {
                                **spec,
                                "status": "failed",
                                "device": "cuda:0",
                                "stage": "download",
                                "error": f"Pinned public snapshot unavailable: {failed.get('error_type', failed['exit_code'])}",
                            }
                            loads.append(receipt)
                            progress.put({"model_load": receipt})
                            continue
                        try:
                            diagnostic.run_checkpoint(
                                spec,
                                tasks,
                                entries,
                                cache,
                                deadline,
                                progress,
                                rows,
                                loads,
                                dtype=diagnostic.torch.bfloat16,
                                minimum_ram_bytes=16 * diagnostic.GIB,
                                decoder=GermanTurns(
                                    None, native=german_capacity_models.native_generation(spec["label"])
                                ),
                                gpu_snapshot=snapshot,
                            )
                        except Exception as exc:
                            if time.time() >= deadline or (rows and rows[-1]["finish_reason"] == "time_limit"):
                                raise
                            if not loads or loads[-1]["label"] != spec["label"]:
                                loads.append({**spec, "device": "cuda:0"})
                            receipt = loads[-1]
                            receipt.update(
                                status="failed",
                                stage=receipt.get("stage", "load"),
                                error=f"{type(exc).__name__}: {exc}",
                            )
                            progress.put({"model_load": receipt})
                        if loads[-1]["status"] == "failed":
                            gc.collect()
                            diagnostic.torch.cuda.empty_cache()
            else:
                diagnostic.run_checkpoint(
                    MODEL,
                    tasks,
                    payload["order"],
                    cache,
                    deadline,
                    progress,
                    rows,
                    loads,
                    dtype=diagnostic.torch.float32,
                    minimum_ram_bytes=22 * diagnostic.GIB,
                    decoder=GermanTurns(search_public_datasets),
                )
        return {
            "rows": rows,
            "model_loads": loads,
            **({"downloads": downloads} if capacity else {}),
            "preflight": preflight,
            "function_seconds": time.monotonic() - started,
        }
    finally:
        timer.cancel()


def full_receipt(result, order):
    paired = [{"model": r["model"], "task_id": r["task_id"], "mode": r["mode"]} for r in result["rows"]]
    expected = list(dict.fromkeys(e["model"] for e in order))
    return (
        paired == order
        and [m["label"] for m in result["model_loads"]] == expected
        and all(m["status"] == "released" for m in result["model_loads"])
        and all(r["finish_reason"] in {"eos", "length"} for r in result["rows"])
    )


def completion_status(result, order, capacity):
    if full_receipt(result, order):
        return "complete"
    if not capacity:
        return None
    loads = result["model_loads"]
    if [m["label"] for m in loads] != list(dict.fromkeys(e["model"] for e in order)):
        return None
    available = []
    for load in loads:
        group = [e for e in order if e["model"] == load["label"]]
        if load["status"] == "failed" and load.get("error") and load.get("stage"):
            received = sum(r["model"] == load["label"] for r in result["rows"])
            group = group[:received]
        elif load["status"] != "released":
            return None
        available.extend(group)
    observed = [{k: r[k] for k in ("model", "task_id", "mode")} for r in result["rows"]]
    if available == observed and all(r["finish_reason"] in {"eos", "length"} for r in result["rows"]):
        return "complete_with_failures"
    return None


@app.local_entrypoint()
def run_reserved(requests_path: str, output_path: str, requests_sha256: str):
    path = Path(output_path)
    raw = Path(requests_path).read_bytes()
    payload = frozen_requests(raw, requests_sha256)
    capacity = payload["experiment"] == german_capacity_models.EXPERIMENT
    result = json.loads(path.read_bytes())
    deadline = result["deadline_epoch"]
    if result["status"] != "starting" or result["requests_sha256"] != requests_sha256 or time.time() >= deadline:
        raise ValueError("Use an unexpired, newly reserved German trace.")
    call = None
    with modal.Queue.ephemeral() as queue:
        try:
            queue.put(True, partition="permit")
            call = generate.spawn(raw, requests_sha256, deadline, queue)
            result.update(call_id=call.object_id, status="running")
            diagnostic.save(path, result)
            while time.time() < deadline:
                diagnostic.drain(queue, result, path)
                if status := completion_status(result, payload["order"], capacity):
                    result.update(status=status, completion_receipt="remote_progress_queue")
                    break
                try:
                    response = call.get(timeout=min(2, max(0, deadline - time.time())))
                except TimeoutError:
                    continue
                result.update(response)
                status = completion_status(result, payload["order"], capacity)
                if status is None:
                    raise RuntimeError("The completed call differs from the frozen task order or termination policy.")
                result.update(
                    status=status,
                    completion_receipt="remote_function_result",
                    dtype=response["preflight"]["dtype"],
                )
                break
            else:
                raise TimeoutError("The German client reached the absolute deadline.")
        except BaseException as exc:
            result.update(status="interrupted", error=f"{type(exc).__name__}: {exc}")
            diagnostic.save(path, result)
            if call is not None:
                try:
                    diagnostic.drain(queue, result, path)
                    if status := completion_status(result, payload["order"], capacity):
                        result.update(status=status, completion_receipt="recovered_remote_progress_queue")
                        result["transport_error"] = result.pop("error")
                        return
                finally:
                    if result["status"] not in {"complete", "complete_with_failures"}:
                        call.cancel(terminate_containers=True)
            raise
        finally:
            result["timings"]["client_seconds"] = time.time() - result["started_epoch"]
            diagnostic.save(path, result)


def supervise(source, path, digest):
    data = frozen_requests(source.read_bytes(), digest)
    capacity = data["experiment"] == german_capacity_models.EXPERIMENT
    wall_seconds = GPU_WALL_SECONDS if capacity else WALL_SECONDS
    # The profile selects billing. Verify the effective credentials before Modal creates an app.
    env = {key: value for key, value in os.environ.items() if not key.startswith("MODAL_")}
    env["MODAL_PROFILE"] = PROFILE
    env[CAPACITY_ENV] = "1" if capacity else "0"
    lookup = "import modal\nworkspace = modal.Workspace.from_context()\nworkspace.hydrate()\nprint(workspace.name)"
    workspace = subprocess.check_output([sys.executable, "-c", lookup], env=env, timeout=30, text=True).strip()
    if workspace != PROFILE:
        raise ValueError(f"Expected Modal workspace {PROFILE}, got {workspace!r}.")
    started = time.time()
    deadline = started + wall_seconds
    record = {
        "experiment": data["experiment"],
        "app": CAPACITY_APP if capacity else APP_NAME,
        "modal_profile": PROFILE,
        "modal_workspace": workspace,
        "models": data["models"],
        "requests_sha256": digest,
        "order": data["order"],
        "status": "starting",
        "image": diagnostic.IMAGE,
        "device": "cuda:0" if capacity else "cpu",
        "requested_dtype": "torch.bfloat16" if capacity else "torch.float32",
        "dtype": None,
        "seed": diagnostic.SEED,
        "sampling": diagnostic.sampling_settings(),
        "chat_template_kwargs": {"enable_thinking": False},
        "limits": {
            "execution_seconds": GPU_SECONDS if capacity else EXECUTION_SECONDS,
            "wall_seconds": wall_seconds,
            "query_tokens": QUERY_TOKENS,
            "source_tokens": SOURCE_TOKENS,
            "formula_tokens": diagnostic.MAX_NEW_TOKENS,
            "cpu_cores": [4, 8] if capacity else [12, 16],
            "memory_mib": [49152, 65536] if capacity else [24576, 32768],
            "max_attempts": 1,
            "max_containers": 1,
            "platform_retries": 0,
            "generation_budget_usd": 0.73 if capacity else 0.20,
            "compute_envelope_usd": (
                (0.001192 + (8 * 0.04730 + 64 * 0.008) / 3600) * wall_seconds
                if capacity
                else (16 * 0.04730 + 32 * 0.008) * wall_seconds / 3600
            ),
            "price_usd_per_core_hour": 0.04730,
            "price_usd_per_gib_hour": 0.008,
        },
        "preflight": None,
        "call_id": None,
        "rows": [],
        "model_loads": [],
        **({"downloads": []} if capacity else {}),
        "timings": {},
        "started_epoch": started,
        "deadline_epoch": deadline,
    }
    if capacity:
        record["limits"].update(gpu="H100", gpu_count=1, price_usd_per_gpu_second=0.001192, traffic_budget_usd=0.04)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    command = [
        sys.executable,
        "-m",
        "modal",
        "run",
        "--profile",
        PROFILE,
        "-m",
        "competition.forecast_pilot.modal_german::run_reserved",
        "--requests-path",
        str(source.resolve()),
        "--output-path",
        str(path.resolve()),
        "--requests-sha256",
        digest,
    ]
    proc = subprocess.Popen(command, start_new_session=True, env=env)
    try:
        code = proc.wait(timeout=max(0, deadline - time.time()))
    except BaseException:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        raise
    finally:
        final = json.loads(path.read_bytes())
        if final["status"] in {"starting", "running"}:
            final.update(
                status="interrupted", error="The supervised Modal client exited before its completion receipt."
            )
        final["timings"]["supervisor_seconds"] = time.time() - started
        diagnostic.save(path, final)
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests-path", type=Path, required=True)
    parser.add_argument("--requests-sha256", required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    args = parser.parse_args()
    supervise(args.requests_path, args.output_path, args.requests_sha256)
