"""Run the frozen three-checkpoint, two-decoder capacity diagnostic on one native-BF16 CPU."""

import gc
import hashlib
import json
import os
import re
import threading
import time
from collections import Counter
from contextlib import contextmanager
from itertools import groupby, product
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

if not modal.is_local():
    from competition.forecast_pilot.diagnostic_grammar import make_allowed_tokens
    from halo.hardware import available_cpu_count, available_host_ram_bytes, free_disk_bytes
    from halo.model_loading.checkpoint_coverage import from_pretrained_verified
    from halo.model_loading.finalization import finalize_loaded_model
    from halo.model_loading.model_preparation import resolve_auto_model_class

    # Halo installs its kernel dispatch before Transformers imports its modeling code.
    # isort: split
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
EXPERIMENT = "capacity_format_v1"
EXECUTION_SECONDS = 14 * 60
WALL_SECONDS = 16 * 60
MAX_NEW_TOKENS = 80
CPU_LIMIT = 16
SEED = 0
GIB = 2**30
MODEL_IDS = frozenset({"Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen3-4B", "Qwen/Qwen3-8B"})

app = modal.App("halo-capacity-diagnostic")
remote_modules = Path("/root/competition/forecast_pilot")
local_modules = Path(__file__).resolve().parent if modal.is_local() else remote_modules
remote_runner = remote_modules / "modal_diagnostic.py" if __package__ else Path("/root/modal_diagnostic.py")
image = modal.Image.from_registry(IMAGE).entrypoint([]).add_local_file(__file__, str(remote_runner))
for module_name in ("diagnostic_grammar.py", "formula_formats.py", "pilot.py", "evaluation.py", "sources.py"):
    image = image.add_local_file(local_modules / module_name, str(remote_modules / module_name))


def validate_requests(payload):
    if payload.get("experiment") != EXPERIMENT or payload.get("max_new_tokens") != MAX_NEW_TOKENS:
        raise ValueError("The capacity diagnostic requires its frozen experiment name and 80-token limit.")
    models, tasks = payload["models"], payload["tasks"]
    if len(models) != 3 or {m["hub_id"] for m in models} != MODEL_IDS or len({m["label"] for m in models}) != 3:
        raise ValueError("Specify three distinct labels for the three Qwen checkpoints.")
    for model in models:
        if (
            not isinstance(model["label"], str)
            or not model["label"].strip()
            or not isinstance(model["revision"], str)
            or not re.fullmatch("[a-f0-9]{40}", model["revision"])
        ):
            raise ValueError("Each checkpoint requires a nonempty label and a full Hub revision.")
    if not tasks or len({t["id"] for t in tasks}) != len(tasks):
        raise ValueError("Diagnostic tasks must have distinct IDs.")
    for task in tasks:
        if (
            not all(isinstance(task.get(k), str) and task[k].strip() for k in ("id", "kind"))
            or type(task.get("has_external")) is not bool
        ):
            raise ValueError("Each task requires an ID, kind and boolean has_external.")
        messages = task.get("messages")
        if (
            not isinstance(messages, list)
            or len(messages) != 2
            or not all(
                isinstance(m, dict)
                and set(m) == {"role", "content"}
                and m["role"] == role
                and isinstance(m["content"], str)
                and m["content"].strip()
                for m, role in zip(messages, ("system", "user"), strict=True)
            )
        ):
            raise ValueError(f"{task['id']} requires one system message followed by one user message.")
    cells = [(r["model"], r["task_id"], r["mode"]) for r in payload["order"]]
    expected = product((m["label"] for m in models), (t["id"] for t in tasks), ("free", "hard"))
    if Counter(cells) != Counter(expected) or len([label for label, _ in groupby(c[0] for c in cells)]) != 3:
        raise ValueError("Order must contain both decoders on every task once, grouped by checkpoint.")


def sampling_settings():
    return {"do_sample": False, "num_beams": 1, "repetition_penalty": 1.0, "max_new_tokens": MAX_NEW_TOKENS}


def available_ram():
    available = available_host_ram_bytes()
    limit = Path("/sys/fs/cgroup/memory.max")
    if limit.is_file() and (maximum := limit.read_text().strip()) != "max":
        current = int(limit.with_name("memory.current").read_text())
        stat = dict(line.split() for line in limit.with_name("memory.stat").read_text().splitlines())
        remaining = int(maximum) - current + int(stat.get("inactive_file", 0))
        available = remaining if available is None else min(remaining, available)
    return available


def hardware_preflight(precision="bfloat16"):
    if precision not in {"bfloat16", "float32"}:
        raise ValueError(f"Unknown CPU precision: {precision!r}")
    info = {}
    for line in Path("/proc/cpuinfo").read_text().split("\n\n", 1)[0].splitlines():
        key, _, value = line.partition(":")
        info[key.strip()] = value.strip()
    flags = set(info.get("flags", info.get("Features", "")).lower().split())
    native = bool(flags & {"avx512_bf16", "avx512bf16", "amx_bf16", "bf16", "svebf16"})
    backend = torch.backends.mkldnn
    compatible = bool(native and backend.is_available() and backend.enabled)
    torch.set_num_threads(min(CPU_LIMIT, available_cpu_count()))
    preflight = {
        "device": "cpu",
        "dtype": f"torch.{precision}" if precision == "float32" or compatible else None,
        "cpu_model": info.get("model name", os.uname().machine),
        "cpu_flags": sorted(flags),
        "cpu_native_bf16": native,
        "mkldnn_available": backend.is_available(),
        "mkldnn_enabled": bool(backend.enabled),
        "pytorch_threads": torch.get_num_threads(),
        "pytorch_interop_threads": torch.get_num_interop_threads(),
        "available_host_ram_bytes": available_ram(),
        "free_cache_bytes": free_disk_bytes("/tmp"),
    }
    if precision == "bfloat16" and not compatible:
        preflight["error"] = f"Native CPU BF16 and enabled MKLDNN are required on {preflight['cpu_model']}."
    return preflight


def h100_preflight():
    count = torch.cuda.device_count()
    name = torch.cuda.get_device_name(0) if count else None
    capability = list(torch.cuda.get_device_capability(0)) if count else None
    free, total = torch.cuda.mem_get_info(0) if count else (0, 0)
    bf16 = count == 1 and torch.cuda.is_bf16_supported(including_emulation=False)
    preflight = {
        "device": "cuda:0",
        "dtype": None,
        "gpu_count": count,
        "gpu_name": name,
        "gpu_compute_capability": capability,
        "gpu_native_bf16": bf16,
        "free_vram_bytes": free,
        "total_vram_bytes": total,
        "available_host_ram_bytes": available_ram(),
        "free_cache_bytes": free_disk_bytes("/tmp"),
    }
    if not (bf16 and "H100" in name and capability == [9, 0] and free >= 68 * GIB):
        preflight["error"] = "The capacity experiment requires one H100 with native BF16 and 68 GiB free VRAM."
    elif (preflight["available_host_ram_bytes"] or 0) < 22 * GIB or preflight["free_cache_bytes"] < 120 * GIB:
        preflight["error"] = "The overlapping pinned downloads require 120 GiB free scratch and 22 GiB free host RAM."
    else:
        preflight["dtype"] = "torch.bfloat16"
    return preflight


def decode(
    model,
    tokenizer,
    spec,
    task,
    mode,
    deadline,
    *,
    token_limit=MAX_NEW_TOKENS,
    allowed_tokens=None,
    native=None,
):
    messages = task["messages"]
    rendering = {}
    if native is None:
        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            enable_thinking=False,
        )
    else:
        kwargs, prefill = native
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)
        if prefill:
            final_turn = [*messages, {"role": "assistant", "recipient": "user", "content": ""}]
            empty = tokenizer.apply_chat_template(final_turn, tokenize=False, add_generation_prompt=False, **kwargs)
            if empty != prompt + prefill + "<|eot|>":
                raise ValueError("The native template did not verify the frozen final-answer recipient header.")
            prompt += prefill
        inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
        rendering = {"chat_template_kwargs": kwargs, "assistant_prefill": prefill, "rendered_prompt": prompt}
    inputs = inputs.to(model.device)
    prompt_ids = inputs["input_ids"][0].tolist()
    options = sampling_settings()
    options["max_new_tokens"] = token_limit
    if allowed_tokens is not None:
        options["prefix_allowed_tokens_fn"] = allowed_tokens(tokenizer, len(prompt_ids))
    elif mode == "hard":
        options["prefix_allowed_tokens_fn"] = make_allowed_tokens(tokenizer, len(prompt_ids), task["has_external"])
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    eos_ids = [eos] if isinstance(eos, int) else list(eos)
    if not eos_ids or tokenizer.eos_token_id not in eos_ids:
        raise ValueError("The tokenizer's grammar EOS must be among the checkpoint's active EOS IDs.")
    remaining = deadline - time.time() - 3
    if remaining <= 0:
        raise RuntimeError("The original deadline elapsed before the next decode.")
    torch.manual_seed(SEED)
    start = time.monotonic()
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            **options,
            use_cache=True,
            max_time=remaining,
            forced_eos_token_id=None,
            eos_token_id=eos_ids,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_ids[0],
        )
    ids = output[0, len(prompt_ids) :].tolist()
    ended = bool(ids) and ids[-1] in eos_ids
    reason = "eos" if ended else "length" if len(ids) == token_limit else "time_limit"
    return {
        "model": spec["label"],
        "hub_id": spec["hub_id"],
        "revision": spec["revision"],
        "task_id": task["id"],
        "mode": mode,
        "seed": SEED,
        "input_ids": prompt_ids,
        "input_tokens": len(prompt_ids),
        "messages_sha256": hashlib.sha256(
            json.dumps(messages, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        ).hexdigest(),
        "output_ids": ids,
        "output_tokens": len(ids),
        "eos_token_ids": eos_ids,
        "ended_eos": ended,
        "truncated": not ended,
        "finish_reason": reason,
        "seconds": time.monotonic() - start,
        "completion": tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False),
        **rendering,
    }


def run_checkpoint(
    spec,
    tasks,
    entries,
    cache,
    deadline,
    progress,
    rows,
    loads,
    *,
    dtype=None,
    minimum_ram_bytes=0,
    decoder=None,
    gpu_snapshot=None,
):
    device = "cuda:0" if gpu_snapshot is not None else "cpu"
    required = 0 if gpu_snapshot is not None else (20 if spec["hub_id"] == "Qwen/Qwen3-8B" else 12) * GIB
    ram, disk = available_ram(), free_disk_bytes(cache)
    receipt = {
        **spec,
        "available_host_ram_bytes": ram,
        "free_cache_bytes": disk,
        "required_bytes": required,
        "required_ram_bytes": max(required, minimum_ram_bytes),
        "status": "loading",
    }
    if gpu_snapshot is not None:
        receipt.update(stage="load", device=device)
    loads.append(receipt)
    progress.put({"model_load": receipt})
    if (ram or 0) < receipt["required_ram_bytes"] or disk < required:
        raise RuntimeError(f"Insufficient RAM or scratch for {spec['label']}: {receipt}")
    if time.time() >= deadline:
        raise RuntimeError("The deadline elapsed before loading the next checkpoint.")
    options = {"revision": spec["revision"], "cache_dir": cache, "trust_remote_code": False, "token": False}
    source = spec["hub_id"]
    load_options = {}
    if gpu_snapshot is not None:
        source = str(gpu_snapshot)
        options["local_files_only"] = True
        weight_bytes = sum(f.stat().st_size for f in gpu_snapshot.glob("model*.safetensors"))
        free = torch.cuda.mem_get_info(0)[0]
        receipt.update(weight_file_bytes=weight_bytes, free_vram_before_load=free)
        if gpu_snapshot.name != spec["revision"] or not weight_bytes or free < weight_bytes + 4 * GIB:
            raise RuntimeError(f"Pinned safetensors or GPU memory preflight failed for {spec['label']}.")
        torch.cuda.reset_peak_memory_stats(0)
        load_options["excuse_task_head"] = False
    dtype = torch.bfloat16 if dtype is None else dtype
    started = time.monotonic()
    tokenizer = model = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(source, **options)
        auto_class = AutoModelForCausalLM
        attention = "sdpa"
        if gpu_snapshot is not None:
            config = AutoConfig.from_pretrained(source, **options)
            auto_class = resolve_auto_model_class(config)
            load_options["config"] = config
            if getattr(config, "audio_config", None) is not None:
                attention = {"": "sdpa", "text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager"}
            receipt["attention_implementation"] = attention
        model = from_pretrained_verified(
            auto_class,
            source,
            **options,
            **load_options,
            dtype=dtype,
            device_map=device,
            attn_implementation=attention,
        )
        finalize_loaded_model(model)
        if str(model.device) != device or model.dtype != dtype:
            raise RuntimeError(f"Unexpected checkpoint placement: {model.device}/{model.dtype}")
        if gpu_snapshot is not None:
            receipt.update(model_type=model.config.model_type, model_class=type(model).__name__)
            receipt["parameter_devices"] = sorted({str(p.device) for p in model.parameters()})
            receipt["parameter_dtypes"] = sorted({str(p.dtype) for p in model.parameters() if p.is_floating_point()})
            if receipt["parameter_devices"] != [device] or receipt["parameter_dtypes"] != [str(dtype)]:
                raise RuntimeError(f"Checkpoint {spec['label']} is not entirely resident on the H100 in BF16.")
        model.eval()
        if gpu_snapshot is not None:
            receipt["stage"] = "decode"
        receipt.update(status="loaded", dtype=str(model.dtype), load_seconds=time.monotonic() - started)
        progress.put({"model_load": receipt})
        decode_entry = decode if decoder is None else decoder
        for entry in entries:
            row = decode_entry(model, tokenizer, spec, tasks[entry["task_id"]], entry["mode"], deadline)
            rows.append(row)
            progress.put({"row": row})
            if row["finish_reason"] == "time_limit":
                raise RuntimeError("The wall-clock deadline stopped generation before EOS or the token cap.")
    except BaseException as exc:
        if gpu_snapshot is not None:
            receipt.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        del model, tokenizer
        gc.collect()
        receipt["total_seconds"] = time.monotonic() - started
        if gpu_snapshot is not None:
            receipt["peak_gpu_reserved_bytes"] = torch.cuda.max_memory_reserved(0)
            torch.cuda.empty_cache()
            receipt["free_vram_after_release"] = torch.cuda.mem_get_info(0)[0]
        if receipt["status"] != "failed":
            receipt["status"] = "released"
        progress.put({"model_load": receipt})


@app.function(
    image=image,
    include_source=False,
    cpu=(12.0, CPU_LIMIT),
    memory=(24576, 32768),
    min_containers=0,
    max_containers=1,
    buffer_containers=0,
    scaledown_window=2,
    single_use_containers=True,
    retries=0,
    startup_timeout=120,
    timeout=EXECUTION_SECONDS,
    env={
        "HF_HOME": "/tmp/halo-diagnostic-hf",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "HF_XET_CHUNK_CACHE_SIZE_BYTES": "0",
    },
)
def generate(payload, deadline, progress):
    start = time.monotonic()
    deadline = min(deadline, time.time() + EXECUTION_SECONDS)
    if time.time() >= deadline or progress.get(block=False, partition="permit") is not True:
        raise RuntimeError("The deadline expired or the single diagnostic allocation has already started.")
    watchdog = threading.Timer(deadline - time.time(), os._exit, args=(124,))
    watchdog.daemon = True
    watchdog.start()
    try:
        preflight = hardware_preflight()
        progress.put({"preflight": preflight})
        if preflight["dtype"] is None:
            raise RuntimeError(preflight["error"])
        tasks = {t["id"]: t for t in payload["tasks"]}
        specs = {s["label"]: s for s in payload["models"]}
        rows, loads = [], []
        for label, entries in groupby(payload["order"], key=lambda item: item["model"]):
            with TemporaryDirectory(prefix="halo-diagnostic-", dir="/tmp") as cache:
                run_checkpoint(specs[label], tasks, entries, cache, deadline, progress, rows, loads)
        return {
            "preflight": preflight,
            "dtype": preflight["dtype"],
            "rows": rows,
            "model_loads": loads,
            "function_seconds": time.monotonic() - start,
        }
    finally:
        watchdog.cancel()


def save(path, result, suffix=".tmp"):
    temp = path.with_name(path.name + suffix)
    temp.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


@contextmanager
def client_watchdog(path, started, deadline):
    def expire():
        # A blocked SDK call cannot prevent the process from releasing its attached app.
        try:
            receipt = json.loads(path.read_bytes())
            if receipt["status"] in {"starting", "running"}:
                receipt.update(status="interrupted", error="The diagnostic client reached its original deadline.")
                receipt["timings"]["client_seconds"] = time.time() - started
                save(path, receipt, ".timeout.tmp")
        finally:
            os._exit(124)

    timer = threading.Timer(max(0, deadline - time.time()), expire)
    timer.daemon = True
    timer.start()
    try:
        yield
    finally:
        timer.cancel()


def drain(progress, result, path):
    events = progress.get_many(64, block=False)
    for event in events:
        if "row" in event:
            result["rows"].append(event["row"])
        elif "model_load" in event:
            receipt = event["model_load"]
            if result["model_loads"] and result["model_loads"][-1]["label"] == receipt["label"]:
                result["model_loads"][-1] = receipt
            else:
                result["model_loads"].append(receipt)
        elif "preflight" in event:
            result.update(event, dtype=event["preflight"]["dtype"])
        else:
            result.update(event)
    if events:
        save(path, result)


@app.local_entrypoint()
def main(requests_path: str, output_path: str):
    raw = Path(requests_path).read_bytes()
    payload = json.loads(raw)
    validate_requests(payload)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write("{}\n")
    started = time.time()
    deadline = started + WALL_SECONDS
    result = {
        "experiment": EXPERIMENT,
        "status": "starting",
        "image": IMAGE,
        "models": payload["models"],
        "requests_sha256": hashlib.sha256(raw).hexdigest(),
        "device": "cpu",
        "dtype": None,
        "require_bf16": True,
        "preflight": None,
        "call_id": None,
        "limits": {"execution_seconds": EXECUTION_SECONDS, "wall_seconds": WALL_SECONDS},
        "sampling": sampling_settings(),
        "chat_template_kwargs": {"enable_thinking": False},
        "seed": SEED,
        "started_epoch": started,
        "deadline_epoch": deadline,
        "rows": [],
        "model_loads": [],
        "timings": {},
    }
    save(path, result)
    with client_watchdog(path, started, deadline), modal.Queue.ephemeral() as progress:
        call = None
        try:
            progress.put(True, partition="permit")
            if time.time() >= deadline:
                raise RuntimeError("The original deadline elapsed before submission.")
            call = generate.spawn(payload, deadline, progress)
            result.update(status="running", call_id=call.object_id)
            save(path, result)
            while time.time() < deadline:
                drain(progress, result, path)
                try:
                    response = call.get(timeout=max(0, min(2, deadline - time.time())))
                except TimeoutError:
                    continue
                result["timings"]["function_seconds"] = response.pop("function_seconds")
                result.update(response, status="complete")
                break
            else:
                raise RuntimeError("The original diagnostic deadline elapsed.")
        except BaseException as exc:
            result.update(status="interrupted", error=f"{type(exc).__name__}: {exc}")
            if call is not None:
                try:
                    call.cancel(terminate_containers=True)
                finally:
                    drain(progress, result, path)
            raise
        finally:
            result["timings"]["client_seconds"] = time.time() - started
            save(path, result)
