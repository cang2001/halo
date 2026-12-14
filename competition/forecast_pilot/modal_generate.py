"""Generate the eight pilot proposals in one time-limited Modal call and save each turn locally."""

import hashlib
import json
import os
import re
import threading
import time
from collections import Counter
from pathlib import Path

import modal

if not modal.is_local():
    from competition.forecast_pilot.formula_formats import check_proposal
    from halo.hardware import available_cpu_count, available_host_ram_bytes, free_disk_bytes
    from halo.model_loading.checkpoint_coverage import from_pretrained_verified
    from halo.model_loading.finalization import finalize_loaded_model

    # Halo installs its kernel dispatch before Transformers imports its modeling code.
    # isort: split
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
DEVICE = os.environ.get("FORECAST_PILOT_DEVICE", "h100").strip().lower()
if DEVICE not in {"cpu", "h100"}:
    raise ValueError("FORECAST_PILOT_DEVICE must be cpu or h100.")
bf16_setting = os.environ.get("FORECAST_PILOT_REQUIRE_BF16", "0").strip()
if bf16_setting not in {"0", "1"}:
    raise ValueError("FORECAST_PILOT_REQUIRE_BF16 must be 0 or 1.")
REQUIRE_BF16 = bf16_setting == "1"
WALL_SECONDS = (55 if DEVICE == "cpu" else 12) * 60
EXECUTION_SECONDS = (52 if DEVICE == "cpu" else 9) * 60
CPU_LIMIT = 16
VALIDITY_EXPERIMENT = "formula_validity_v2"
VALIDITY_WALL_SECONDS = (27 if REQUIRE_BF16 else 32) * 60
VALIDITY_EXECUTION_SECONDS = (25 if REQUIRE_BF16 else 30) * 60
SELECTIVE_EXPERIMENT = "selective_formula_repair_v3"
SELECTIVE_EXECUTION_SECONDS = 13 * 60
SELECTIVE_WALL_SECONDS = 15 * 60
REFERENCE_DIGESTS = ("reference_requests_sha256", "reference_generations_sha256")
SOURCE_TOKENS = 48
FEATURE_TOKENS = 512
SOURCE_SYSTEM = 'Choose one official series from the catalog. Return only a JSON object with a single "symbol" field.'

app = modal.App("halo-forecast-pilot")
image = modal.Image.from_registry(IMAGE).entrypoint([])
# Match Modal's standard import path for either the script or its package without uploading the whole package.
remote_modules = Path("/root/competition/forecast_pilot")
local_modules = Path(__file__).resolve().parent if modal.is_local() else remote_modules
remote_runner = remote_modules / "modal_generate.py" if __package__ else Path("/root/modal_generate.py")
image = image.add_local_file(__file__, str(remote_runner))
for module_name in ("formula_formats.py", "pilot.py", "evaluation.py", "sources.py"):
    image = image.add_local_file(local_modules / module_name, str(remote_modules / module_name))


def validate_requests(payload):
    experiment = payload.get("experiment")
    if experiment not in (None, VALIDITY_EXPERIMENT, SELECTIVE_EXPERIMENT):
        raise ValueError(f"Unknown pilot experiment {experiment!r}.")
    tasks = payload["tasks"]
    if len(tasks) != 8 or len({t["id"] for t in tasks}) != 8:
        raise ValueError("The pilot requires eight distinct task IDs.")
    groups = Counter((t["industry"], t["arm"]) for t in tasks)
    industries = sorted({t["industry"] for t in tasks})
    if len(industries) != 2 or groups != {(industry, arm): 2 for industry in industries for arm in ("raw", "web")}:
        raise ValueError("Each of two industries requires two raw and two web proposals.")
    if experiment in (VALIDITY_EXPERIMENT, SELECTIVE_EXPERIMENT):
        if set(industries) != {"Chips", "Rtail"}:
            raise ValueError("The formula validity pilot requires Chips and Rtail.")
        for industry, arm in groups:
            pair = [t for t in tasks if t["industry"] == industry and t["arm"] == arm]
            if {t.get("interface") for t in pair} != {"infix", "typed"}:
                raise ValueError(f"{industry}/{arm} requires one infix and one typed task.")
            if any("seed" not in t for t in pair) or pair[0]["seed"] != pair[1]["seed"]:
                raise ValueError(f"{industry}/{arm} requires one common, explicit seed.")
            if (
                experiment == VALIDITY_EXPERIMENT
                and arm == "web"
                and pair[0].get("source_prompt") != pair[1].get("source_prompt")
            ):
                raise ValueError(f"{industry}/web requires the same source prompt across interfaces.")
    if experiment == SELECTIVE_EXPERIMENT:
        for key in REFERENCE_DIGESTS:
            digest = payload.get(key)
            if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
                raise ValueError(f"The selective repair requests require a SHA-256 digest in {key}.")
        for task in tasks:
            text_fields = ("id", "initial_completion", "repair_feedback")
            if not all(isinstance(task.get(key), str) and task[key].strip() for key in text_fields):
                raise ValueError("Each repair requires an ID, a nonempty original completion and repair feedback.")
            if type(task["seed"]) is not int or not 0 <= task["seed"] < 2**63:
                raise ValueError(f"Invalid original sampling seed for {task['id']}.")
            messages = task.get("initial_messages")
            if (
                not isinstance(messages, list)
                or len(messages) != 2
                or not all(
                    isinstance(message, dict)
                    and set(message) == {"role", "content"}
                    and message["role"] == role
                    and isinstance(message["content"], str)
                    and message["content"].strip()
                    for message, role in zip(messages, ("system", "user"), strict=True)
                )
            ):
                raise ValueError(f"{task['id']} must replay exactly the original system and user messages.")
            if "source_symbol" not in task or (
                task["source_symbol"] is not None
                and (
                    task["arm"] == "raw"
                    or not isinstance(task["source_symbol"], str)
                    or not task["source_symbol"].strip()
                )
            ):
                raise ValueError(f"Invalid frozen source symbol for {task['id']}.")
        return
    catalog = payload["catalog"]
    if not catalog or len({entry["symbol"] for entry in catalog}) != len(catalog):
        raise ValueError("Provide a nonempty catalog with distinct symbols.")
    for entry in catalog:
        if not all(isinstance(entry.get(k), str) and entry[k].strip() for k in ("symbol", "title", "url")):
            raise ValueError("Each catalog record requires a symbol, title and URL.")
    for task in tasks:
        keys = ("id", "industry", "system", "prompt", *(("source_prompt",) if task["arm"] == "web" else ()))
        if not all(isinstance(task.get(k), str) and task[k].strip() for k in keys):
            raise ValueError(f"Missing text for task {task['id']!r}.")
        group = (task["industry"], task["arm"])
        # Matching industry and proposal ordinal use the same final sampling seed across arms.
        ordinal = 2 - groups[group]
        groups[group] -= 1
        task.setdefault("seed", 42000 + 2 * industries.index(task["industry"]) + ordinal)
        if type(task["seed"]) is not int or not 0 <= task["seed"] < 2**63:
            raise ValueError(f"Invalid sampling seed for task {task['id']!r}.")


def source_selection(completion, catalog):
    answer = completion.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", answer, flags=re.DOTALL | re.IGNORECASE)
    try:
        choice = json.loads(fence.group(1) if fence else answer)
    except json.JSONDecodeError:
        return None, "Source completion was not valid JSON."
    if not isinstance(choice, dict) or set(choice) != {"symbol"} or not isinstance(choice["symbol"], str):
        return None, 'Source selection requires a JSON object containing one string field named "symbol".'
    record = catalog.get(choice["symbol"])
    if record is None:
        return None, "Selected symbol is absent from the supplied catalog."
    return record, None


def sampling_settings(max_tokens):
    return {"temperature": 0.7, "top_p": 0.9, "top_k": 20, "do_sample": True, "max_new_tokens": max_tokens}


def generate_turn(model, tokenizer, kind, seed, messages, max_tokens, deadline):
    encoded = tokenizer.apply_chat_template(
        messages, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=True
    ).to(model.device)
    available = deadline - time.time()
    if available <= 1:
        raise RuntimeError("The invocation reached its original wall-clock deadline.")
    sampling = sampling_settings(max_tokens)
    start = time.monotonic()
    torch.manual_seed(seed)
    with torch.inference_mode():
        sequence = model.generate(
            **encoded, **sampling, max_time=available, use_cache=True, pad_token_id=tokenizer.pad_token_id
        )
    prompt_length = encoded["input_ids"].shape[1]
    tokens = sequence[0, prompt_length:].tolist()
    return {
        "kind": kind,
        "seed": seed,
        "messages": messages,
        "completion": tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False),
        "input_tokens": prompt_length,
        "output_tokens": len(tokens),
        "output_token_ids": tokens,
        "sampling": sampling,
        "seconds": time.monotonic() - start,
    }


def formula_turns(task, row, messages, model, tokenizer, deadline, progress):
    first = generate_turn(model, tokenizer, "features", task["seed"], messages, FEATURE_TOKENS, deadline)
    first["call_id"] = f"{task['id']}/features"
    has_external = row["source_symbol"] is not None
    row["turns"].append(first)
    try:
        validation = check_proposal(first["completion"], task["interface"], has_external)
        first["validation"] = validation
    finally:
        progress.put({"task": row})

    if validation["valid"]:
        feedback = 'The formula passed the target-free validation probe. Reply exactly {"keep":true}.'
    else:
        feedback = (
            "The formula failed the target-free validation probe. "
            f"Diagnostics: {json.dumps(validation, ensure_ascii=False)}\n"
            "Correct the errors and return the full proposal in the original interface."
        )
    repair_messages = [
        *messages,
        {"role": "assistant", "content": first["completion"]},
        {"role": "user", "content": feedback},
    ]
    second = generate_turn(model, tokenizer, "repair", task["seed"] + 1, repair_messages, FEATURE_TOKENS, deadline)
    second["call_id"] = f"{task['id']}/repair"
    row["turns"].append(second)
    if validation["valid"]:
        try:
            acknowledgment = json.loads(second["completion"])
        except json.JSONDecodeError:
            acknowledgment = None
        second["validation"] = {
            "kind": "keep",
            "valid": isinstance(acknowledgment, dict)
            and set(acknowledgment) == {"keep"}
            and acknowledgment["keep"] is True,
        }
        row["selected"] = "first"
    else:
        validation = check_proposal(second["completion"], task["interface"], has_external)
        second["validation"] = validation
        row["selected"] = "second" if validation["valid"] else "baseline"
    if validation["valid"]:
        row["completion"] = json.dumps({"features": validation["features"]}, ensure_ascii=False)


def generate_proposals(payload, model, tokenizer, deadline, progress):
    if payload.get("experiment") == SELECTIVE_EXPERIMENT:
        results = []
        for task in payload["tasks"]:
            messages = [
                *task["initial_messages"],
                {"role": "assistant", "content": task["initial_completion"]},
                {"role": "user", "content": task["repair_feedback"]},
            ]
            turn = generate_turn(
                model, tokenizer, "selective_repair", task["seed"] + 1, messages, FEATURE_TOKENS, deadline
            )
            turn["call_id"] = f"{task['id']}/selective_repair"
            row = {key: task[key] for key in ("id", "industry", "arm", "interface", "seed", "source_symbol")}
            row["turns"] = [turn]
            progress.put({"task": row})
            results.append(row)
        return results
    validity = payload.get("experiment") == VALIDITY_EXPERIMENT
    catalog = {entry["symbol"]: entry for entry in payload["catalog"]}
    source_turns = {}
    results = []
    for task in payload["tasks"]:
        row = {k: task[k] for k in ("id", "arm", "industry", "seed")}
        row.update(source_symbol=None, source_record=None, source_error=None, completion="", turns=[])
        if validity:
            row.update(interface=task["interface"], selected=None, completion=None, source_call_id=None)
        prompt = task["prompt"]
        if task["arm"] == "web":
            source_id = f"source/{task['industry']}/{task['seed']}" if validity else task["id"]
            if source_id not in source_turns:
                messages = [
                    {"role": "system", "content": SOURCE_SYSTEM},
                    {"role": "user", "content": task["source_prompt"]},
                ]
                turn = generate_turn(
                    model, tokenizer, "source", task["seed"] + 10000, messages, SOURCE_TOKENS, deadline
                )
                if validity:
                    turn["call_id"] = source_id
                record, error = source_selection(turn["completion"], catalog)
                source_turns[source_id] = turn, record, error
            turn, record, error = source_turns[source_id]
            if validity:
                row["source_call_id"] = source_id
            row.update(source_record=record, source_symbol=record["symbol"] if record else None, source_error=error)
            row["turns"].append(turn)
            progress.put({"task": row})
            evidence = {"error": error} if error else record
            prompt += "\n\nResult of official series lookup:\n" + json.dumps(evidence, ensure_ascii=False)
        messages = [{"role": "system", "content": task["system"]}, {"role": "user", "content": prompt}]
        if validity:
            try:
                formula_turns(task, row, messages, model, tokenizer, deadline, progress)
            finally:
                progress.put({"task": row})
        else:
            turn = generate_turn(model, tokenizer, "features", task["seed"], messages, FEATURE_TOKENS, deadline)
            row["turns"].append(turn)
            row["completion"] = turn["completion"]
            progress.put({"task": row})
        results.append(row)
    return results


def execution_limits(experiment):
    if experiment is None:
        return EXECUTION_SECONDS, WALL_SECONDS
    if DEVICE != "cpu":
        raise ValueError(f"{experiment} requires FORECAST_PILOT_DEVICE=cpu.")
    if experiment == VALIDITY_EXPERIMENT:
        return VALIDITY_EXECUTION_SECONDS, VALIDITY_WALL_SECONDS
    if experiment == SELECTIVE_EXPERIMENT and REQUIRE_BF16:
        return SELECTIVE_EXECUTION_SECONDS, SELECTIVE_WALL_SECONDS
    if experiment == SELECTIVE_EXPERIMENT:
        raise ValueError("Selective repair requires FORECAST_PILOT_REQUIRE_BF16=1.")
    raise ValueError(f"Unknown pilot experiment {experiment!r}.")


@app.function(
    image=image,
    include_source=False,
    **({"cpu": (12.0, CPU_LIMIT)} if DEVICE == "cpu" else {"cpu": (2.0, 4.0), "gpu": "H100"}),
    memory=(24576, 32768),
    min_containers=0,
    max_containers=1,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
    retries=0,
    startup_timeout=180,
    timeout=EXECUTION_SECONDS,
    env={
        "FORECAST_PILOT_DEVICE": DEVICE,
        "FORECAST_PILOT_REQUIRE_BF16": bf16_setting,
        "HF_HOME": "/tmp/forecast-hf",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    },
)
def generate(payload, deadline, progress):
    start = time.monotonic()
    experiment = payload.get("experiment")
    execution, wall = execution_limits(experiment)
    deadline = min(deadline, time.time() + (execution if experiment else wall))
    if time.time() >= deadline:
        raise RuntimeError("The original deadline elapsed before this container started.")
    # Release the container if the client disconnects during a Hub fetch or a model operation.
    watchdog = threading.Timer(deadline - time.time(), os._exit, args=(124,))
    watchdog.daemon = True
    watchdog.start()
    try:
        cpu_info = {}
        for line in Path("/proc/cpuinfo").read_text().split("\n\n", 1)[0].splitlines():
            key, _, value = line.partition(":")
            cpu_info[key.strip()] = value.strip()
        flags = set(cpu_info.get("flags", cpu_info.get("Features", "")).lower().split())
        dtype = torch.bfloat16
        device = "cpu" if DEVICE == "cpu" else "cuda:0"
        gpu_name = free_vram = None
        native_bf16 = mkldnn_available = mkldnn_enabled = None
        if DEVICE == "cpu":
            torch.set_num_threads(min(CPU_LIMIT, available_cpu_count()))
            native_bf16 = bool(flags & {"avx512_bf16", "avx512bf16", "amx_bf16", "bf16", "svebf16"})
            mkldnn_available = torch.backends.mkldnn.is_available()
            mkldnn_enabled = torch.backends.mkldnn.enabled
            if not native_bf16 or not mkldnn_available:
                dtype = torch.float32
        else:
            if torch.cuda.device_count() != 1 or "H100" not in torch.cuda.get_device_name(0):
                raise RuntimeError("An exclusive single H100 is required.")
            gpu_name = torch.cuda.get_device_name(0)
            free_vram = torch.cuda.mem_get_info(0)[0]
        ram_bytes = available_host_ram_bytes()
        memory_limit = Path("/sys/fs/cgroup/memory.max")
        if memory_limit.is_file() and (limit := memory_limit.read_text().strip()) != "max":
            available = int(limit) - int(memory_limit.with_name("memory.current").read_text().strip())
            ram_bytes = min(ram_bytes, available) if ram_bytes is not None else available
        preflight = {
            "device": device,
            "dtype": str(dtype),
            "cpu_model": cpu_info.get("model name", os.uname().machine),
            "cpu_flags": sorted(flags),
            "pytorch_threads": torch.get_num_threads(),
            "pytorch_interop_threads": torch.get_num_interop_threads(),
            "gpu": gpu_name,
            "free_vram_bytes": free_vram,
            "available_host_ram_bytes": ram_bytes,
            "free_cache_bytes": free_disk_bytes("/tmp/forecast-hf"),
        }
        if DEVICE == "cpu":
            preflight.update(
                cpu_native_bf16=native_bf16, mkldnn_available=mkldnn_available, mkldnn_enabled=mkldnn_enabled
            )
            if REQUIRE_BF16 and not (native_bf16 and mkldnn_available and mkldnn_enabled):
                preflight["error"] = (
                    f"Native BF16 required on {preflight['cpu_model']}. CPU BF16 flag={native_bf16}, "
                    f"MKLDNN available={mkldnn_available}, enabled={mkldnn_enabled}."
                )
        hardware = {"preflight": preflight}
        if experiment == SELECTIVE_EXPERIMENT:
            hardware["dtype"] = preflight["dtype"]
        progress.put(hardware)
        if "error" in preflight:
            raise RuntimeError(preflight["error"])
        needed_ram = (20 if dtype == torch.float32 else 10) * 2**30
        if (
            (free_vram is not None and free_vram < 16 * 2**30)
            or (preflight["available_host_ram_bytes"] or 0) < needed_ram
            or preflight["free_cache_bytes"] < 12 * 2**30
        ):
            raise RuntimeError(f"Insufficient free memory or cache space: {preflight}")
        hub_options = {"revision": REVISION, "trust_remote_code": False, "token": False}
        tokenizer = AutoTokenizer.from_pretrained(MODEL, **hub_options)
        model = from_pretrained_verified(
            AutoModelForCausalLM,
            MODEL,
            **hub_options,
            dtype=dtype,
            device_map=device,
            attn_implementation="sdpa",
        )
        finalize_loaded_model(model)
        if str(model.device) != device or model.dtype != dtype:
            raise RuntimeError(f"Expected {device}/{dtype}, got {model.device}/{model.dtype}.")
        model.eval()
        load_seconds = time.monotonic() - start
        progress.put({"load_seconds": load_seconds})
        results = generate_proposals(payload, model, tokenizer, deadline, progress)
        return {
            "tasks": results,
            **hardware,
            "timings": {"load_seconds": load_seconds, "function_seconds": time.monotonic() - start},
        }
    finally:
        watchdog.cancel()


def save_result(path, result):
    partial = path.with_name(path.name + ".tmp")
    partial.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    partial.replace(path)


def receive_progress(queue, rows, result, path):
    events = queue.get_many(32, block=False)
    for event in events:
        if "task" in event:
            row = event["task"]
            rows[row["id"]] = row
            result["tasks"] = list(rows.values())
        elif "load_seconds" in event:
            result["timings"]["load_seconds"] = event["load_seconds"]
        else:
            result.update(event)
    if events:
        save_result(path, result)


@app.local_entrypoint()
def main(requests_path: str, output_path: str):
    raw = Path(requests_path).read_bytes()
    payload = json.loads(raw)
    validate_requests(payload)
    experiment = payload.get("experiment")
    execution, wall = execution_limits(experiment)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Reserve this invocation before spending so an accidental rerun cannot launch it twice.
    with path.open("x", encoding="utf-8") as stream:
        stream.write("{}\n")
    started = time.time()
    deadline = started + wall
    result = {
        "status": "starting",
        "model": MODEL,
        "revision": REVISION,
        "image": IMAGE,
        "device": DEVICE,
        "require_bf16": REQUIRE_BF16,
        "workload": "baseline model inference",
        "requests_sha256": hashlib.sha256(raw).hexdigest(),
        "started_epoch": started,
        "deadline_epoch": deadline,
        "tasks": [],
        "timings": {},
    }
    if experiment:
        result["experiment"] = experiment
        result["limits"] = {"execution_seconds": execution, "wall_seconds": wall}
    if experiment == SELECTIVE_EXPERIMENT:
        result.update({key: payload[key] for key in REFERENCE_DIGESTS})
        result["sampling"] = sampling_settings(FEATURE_TOKENS)
    save_result(path, result)
    rows = {}
    with modal.Queue.ephemeral() as progress:
        call = None
        try:
            if time.time() >= deadline:
                raise RuntimeError("The original deadline elapsed before submitting the invocation.")
            function = generate.with_options(timeout=execution) if experiment else generate
            call = function.spawn(payload, deadline, progress)
            result.update(status="running", call_id=call.object_id)
            save_result(path, result)
            while time.time() < deadline:
                receive_progress(progress, rows, result, path)
                try:
                    response = call.get(timeout=max(0, min(2, deadline - time.time())))
                except TimeoutError:
                    continue
                result.update(response, status="complete")
                break
            else:
                raise RuntimeError("The invocation reached its original wall-clock deadline.")
        except BaseException as exc:
            result.update(status="interrupted", error=f"{type(exc).__name__}: {exc}")
            if call is not None:
                try:
                    call.cancel(terminate_containers=True)
                finally:
                    receive_progress(progress, rows, result, path)
            raise
        finally:
            result["timings"]["client_seconds"] = time.time() - started
            save_result(path, result)
