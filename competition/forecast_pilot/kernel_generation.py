"""Freeze matched Beijing kernel prompts, generate with a local Qwen GGUF and audit the raw replies."""

import argparse
import hashlib
import json
import logging
import math
import os
import platform
import socket
import subprocess
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import psutil

from competition.forecast_pilot.kernel_features import parse_program

logger = logging.getLogger(__name__)

EXPERIMENT = "beijing_kernel_generation_v1"
CHECKPOINT = {
    "hub_id": "Qwen/Qwen3-4B-Instruct-2507",
    "revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
    "quantized_repo": "bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF",
    "quantized_revision": "ae44f08e1392f39c0e474af10c3ff8355c8b6688",
    "filename": "Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
    "bytes": 2497280736,
    "sha256": "2fde00ce69dd4899c70d020845e2638353015bba0fdf161b3eb965f2bca4464e",
    "quantization": "Q4_K_M",
}
RUNTIME = {
    "tag": "b13056",
    "revision": "d7e1e799b8d5c0c510b6656e079df62fe4f889ac",
    "macos_arm64_archive_sha256": "e85d607fc55a8bc051df0238c930c7432756f93bf31623ad06a346dea1fc86b1",
    "macos_arm64_server_sha256": "4f93ed7028b726f0df2db407d81621d939c7afff92625abd48ae1bba8f74bed6",
}
INPUT_NAMES = ("pm", "peak", "pm10", "no2", "temp", "dew", "wind", "rain", "pres", "last")
FORECAST_SEEDS = (101, 202, 303, 404, 505)
FORMAT_SEEDS = (1101, 1202, 1303)
ARMS = ("selection", "construction")
SAMPLING = {
    "n_predict": 320,
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 20,
    "min_p": 0.0,
    "repeat_penalty": 1.0,
    "samplers": ["top_k", "top_p", "temperature"],
    "ignore_eos": False,
    "cache_prompt": False,
    "return_tokens": True,
}
GRAMMAR = (
    'A catalog feature has the form ["ref",ID]. A constructed feature can also be ["value",SIG] or '
    '["kernel",K,Q]. A SIG is an input name in quotes, ["fir",input,[weights]], ["abs",SIG], or '
    '["add",SIG,SIG], ["sub",SIG,SIG], ["mul",SIG,SIG], with at most three nested signal operations. '
    "FIR takes one to seven numeric weights of magnitude at most 8, with at least one nonzero weight. "
    "The first weight applies to the latest available daily input, then one day earlier, in order. "
    'A primitive K is ["rbf",coordinates,bandwidth] or ["laplace",coordinates,bandwidth]. '
    "Coordinates are one to three distinct signals in a JSON array. Bandwidth is a number from 0.25 to 4. "
    'One composition is allowed: ["sum",primitive,primitive] or ["product",primitive,primitive]. '
    "Q is 25, 50 or 75. The anchor is a training row chosen by that percentile of the first coordinate. "
    "Use three distinct features in order."
)
DOCUMENT = 'Return one JSON object with exactly the fields "version" (integer 2) and "features" (array of the three feature specifications).'
SIMPLE = "Return one bare JSON array of the three feature specifications."
SYSTEM = (
    "You design forecasting features. Follow the requested format and return only JSON. Omit Markdown and commentary."
)
SELECTION_INTENTS = (
    ("pm_memory", "coarse_pm", "pm_high"),
    ("wind_change", "pm_dryness", "weather_middle"),
    ("pressure_change", "peak_end_gap", "pollution_weather"),
)
CONSTRUCTION_INTENTS = (
    (
        "First give the value of a three-tap FIR on pm with latest-to-oldest weights 2, minus 1, and 0.5. "
        "Second give an RBF kernel over wind then dew, bandwidth 0.75, anchored at percentile 25. "
        "Third give a product whose left kernel is RBF over pm then wind with bandwidth 1.25 and whose "
        "right kernel is Laplace over rain with bandwidth 0.5. Anchor the product at percentile 75.",
        [
            ["value", ["fir", "pm", [2, -1, 0.5]]],
            ["kernel", ["rbf", ["wind", "dew"], 0.75], 25],
            ["kernel", ["product", ["rbf", ["pm", "wind"], 1.25], ["laplace", ["rain"], 0.5]], 75],
        ],
    ),
    (
        "First reference the catalog ID dew_gap. Second give the value of a no2 FIR whose weights, "
        "starting with the latest available day, are 0.5, 0.25 and minus 0.25. Third give a sum whose "
        "left kernel is Laplace over temp then pres with bandwidth 2 and whose right kernel is RBF over "
        "last with bandwidth 0.75. Anchor the sum at percentile 50.",
        [
            ["ref", "dew_gap"],
            ["value", ["fir", "no2", [0.5, 0.25, -0.25]]],
            ["kernel", ["sum", ["laplace", ["temp", "pres"], 2], ["rbf", ["last"], 0.75]], 50],
        ],
    ),
    (
        "First give the absolute value of peak minus last. Second give a Laplace kernel with coordinates "
        "in this order: a wind FIR weighted 1 today and minus 0.5 the preceding day, and rain. Use "
        "bandwidth 1.5 and anchor percentile 50. Third give a product of Laplace over dew with bandwidth "
        "1 on the left and RBF over peak then temp with bandwidth 2 on the right. Use anchor percentile 25.",
        [
            ["value", ["abs", ["sub", "peak", "last"]]],
            ["kernel", ["laplace", [["fir", "wind", [1, -0.5]], "rain"], 1.5], 50],
            ["kernel", ["product", ["laplace", ["dew"], 1], ["rbf", ["peak", "temp"], 2]], 25],
        ],
    ),
)


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _canonical(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _hash_object(obj):
    return hashlib.sha256(_canonical(obj).encode()).hexdigest()


def _save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _messages(instruction):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": instruction}]


def build_requests(card, catalog):
    """Pair task contexts and seeds; keep the expected diagnostic features outside the messages."""
    if not isinstance(card, dict) or not card or not isinstance(catalog, dict) or len(catalog) < 3:
        raise ValueError("Expected a task card and a nonempty feature catalog")
    catalog_text = _canonical(catalog)
    context = f"Task card\n{_canonical(card)}\n\nCatalog of IDs and their expansions\n{catalog_text}"
    inputs = ", ".join(INPUT_NAMES)
    tasks = []

    def add(kind, arm, fmt, seed, instruction, expected=None):
        tasks.append(
            {
                "id": f"{kind}/{arm}/{seed}/{fmt}",
                "kind": kind,
                "arm": arm,
                "format": fmt,
                "seed": seed,
                "messages": _messages(instruction),
                "expected": expected,
            }
        )

    for i, seed in enumerate(FORECAST_SEEDS):
        for arm in ARMS if i % 2 == 0 else ARMS[::-1]:
            available = (
                "Select all three features by their catalog IDs. Each entry must be a reference."
                if arm == "selection"
                else "You may use references or construct features. Include at least one genuinely new similarity "
                "kernel whose expanded specification is absent from the catalog."
            )
            add(
                "forecast",
                arm,
                "document",
                seed,
                f"{context}\n\n{GRAMMAR}\nAllowed inputs: {inputs}.\n"
                f"Propose exactly three features that jointly help predict the target beyond the supplied "
                f"baseline on future dates. {available}\n{DOCUMENT}",
            )
    for i, seed in enumerate(FORMAT_SEEDS):
        for arm in ARMS:
            if arm == "selection":
                ids = SELECTION_INTENTS[i]
                goal = f"Reference the catalog IDs in this order: first {ids[0]}, second {ids[1]}, third {ids[2]}."
                expected = [["ref", name] for name in ids]
            else:
                goal, expected = CONSTRUCTION_INTENTS[i]
            parse_program(_canonical({"version": 2, "features": expected}), arm, catalog, INPUT_NAMES)
            fixed = f"Represent the following three supplied features exactly in their stated order.\n{GRAMMAR}\nAllowed inputs: {inputs}.\nCatalog of IDs and their expansions\n{catalog_text}\n\n{goal}"
            for fmt in ("simple", "document") if i % 2 == 0 else ("document", "simple"):
                add("format", arm, fmt, seed, f"{fixed}\n{SIMPLE if fmt == 'simple' else DOCUMENT}", expected)
    return {
        "experiment": EXPERIMENT,
        "checkpoint": CHECKPOINT,
        "runtime": RUNTIME,
        "sampling": SAMPLING,
        "input_names": list(INPUT_NAMES),
        "task_card": card,
        "catalog": catalog,
        "tasks": tasks,
    }


def _requests(path):
    requests = json.loads(path.read_bytes())
    if requests != build_requests(requests["task_card"], requests["catalog"]):
        raise ValueError("Prompts, expected programs or inference settings differ from the frozen builder")
    return requests


def _not_finite(token):
    raise ValueError(f"Invalid JSON number {token}")


def _unique_object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"Duplicate JSON key {key}")
        out[key] = value
    return out


def check_answer(task, raw, catalog):
    """Measure syntax, expanded program legality, literal novelty and ordered diagnostic fidelity."""
    result = {
        "json_syntax": False,
        "outer_shape": False,
        "valid": False,
        "error": None,
        "expanded": [],
        "new_kernel": None,
        "faithful": False if task["kind"] == "format" else None,
    }
    try:
        obj = json.loads(raw, parse_constant=_not_finite)
        result["json_syntax"] = True
        obj = json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_not_finite)
        if task["format"] == "simple":
            if not isinstance(obj, list) or len(obj) != 3:
                raise ValueError("Expected a bare array of exactly three features")
            obj = {"version": 2, "features": obj}
        if (
            not isinstance(obj, dict)
            or set(obj) != {"version", "features"}
            or type(obj["version"]) is not int
            or obj["version"] != 2
            or not isinstance(obj["features"], list)
            or len(obj["features"]) != 3
        ):
            raise ValueError("Expected exactly version 2 and an array of three features")
        result["outer_shape"] = True
        expanded = parse_program(_canonical(obj), task["arm"], catalog, INPUT_NAMES)
        result.update(
            valid=True,
            expanded=expanded,
            new_kernel=any(value[0] == "kernel" and value not in catalog.values() for value in expanded),
        )
        if task["expected"] is not None:
            gold = parse_program(
                _canonical({"version": 2, "features": task["expected"]}), task["arm"], catalog, INPUT_NAMES
            )
            result["faithful"] = expanded == gold
    except (ValueError, TypeError, RecursionError, OverflowError) as exc:
        result["error"] = str(exc)
    return result


def _get(host, endpoint, payload=None, timeout=1200):
    req = urllib.request.Request(
        host + endpoint,
        data=None if payload is None else _canonical(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    # Loopback requests should never pass through a host proxy or use a credential handler.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as response:
        return json.load(response)


def _runtime_info(model, runtime):
    if model.stat().st_size != CHECKPOINT["bytes"] or _digest(model) != CHECKPOINT["sha256"]:
        raise ValueError("The GGUF size or SHA-256 disagrees with the frozen public quantization")
    version = subprocess.run([runtime, "--version"], capture_output=True, text=True, check=True)
    reported = (version.stdout + version.stderr).strip()
    if "build 13056" not in reported or RUNTIME["revision"][:9] not in reported:
        raise ValueError("Expected the pinned llama.cpp build 13056")
    binary_digest = _digest(runtime)
    if (
        platform.system() == "Darwin"
        and platform.machine() == "arm64"
        and binary_digest != RUNTIME["macos_arm64_server_sha256"]
    ):
        raise ValueError("The macOS ARM64 server binary differs from the verified release")
    return {
        "checkpoint": CHECKPOINT,
        "quantizer_model_card": (
            f"https://huggingface.co/{CHECKPOINT['quantized_repo']}/blob/{CHECKPOINT['quantized_revision']}/README.md"
        ),
        "upstream_revision_note": "The pilot pins the upstream model. The quantizer's card identifies that checkpoint by Hub ID without specifying its commit.",
        "runtime_version": reported,
        "runtime_release": f"https://github.com/ggml-org/llama.cpp/releases/tag/{RUNTIME['tag']}",
        "server_sha256": binary_digest,
        "native_libraries_sha256": {
            p.name: _digest(p) for p in sorted(runtime.parent.glob("*.dylib")) if p.is_file() and not p.is_symlink()
        },
        "machine": platform.machine(),
        "system": platform.system(),
        "cpu_count": os.cpu_count(),
        "physical_memory_bytes": psutil.virtual_memory().total,
        "device": "CPU",
    }


@contextmanager
def _server(model, runtime, log):
    with socket.socket() as address:
        address.bind(("127.0.0.1", 0))
        port = address.getsockname()[1]
    host = f"http://127.0.0.1:{port}"
    flags = [
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--model",
        str(model.resolve()),
        "--device",
        "none",
        "--gpu-layers",
        "0",
        "--no-kv-offload",
        "--no-op-offload",
        "--offline",
        "--parallel",
        "1",
        "--ctx-size",
        "8192",
        "--threads",
        "6",
        "--threads-batch",
        "6",
        "--no-ui",
        "--no-warmup",
    ]
    # An empty credential environment plus offline mode confines inference to the supplied local file.
    env = {k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL", "TMPDIR") if k in os.environ}
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("xb") as stream:
        proc = subprocess.Popen([runtime, *flags], env=env, stdin=subprocess.DEVNULL, stdout=stream, stderr=stream)
        try:
            until = time.monotonic() + 240
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"Local server exited with status {proc.returncode}; see {log.name}")
                try:
                    health = _get(host, "/health", timeout=2)
                    if health.get("status") == "ok":
                        break
                except (OSError, urllib.error.URLError, TimeoutError):
                    pass
                if time.monotonic() >= until:
                    raise TimeoutError(f"Local server startup exceeded four minutes; see {log.name}")
                time.sleep(0.2)
            yield host, flags
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def _prompt(host, messages):
    text = _get(host, "/apply-template", {"messages": messages})["prompt"]
    expected = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    if text != expected + "<|im_start|>assistant\n":
        raise ValueError("The GGUF template did not render the pinned two-role Qwen Instruct chat format")
    ids = _get(host, "/tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"]
    if not ids or ids[0] != 151644 or len(ids) + SAMPLING["n_predict"] > 8192:
        raise ValueError("Expected Qwen ChatML tokens and room for the complete output budget")
    return text, ids


def _utc():
    return datetime.now(UTC).isoformat()


def _decode(host, task, text, ids, settings=SAMPLING):
    payload = {**settings, "seed": task["seed"], "prompt": ids}
    start = time.monotonic()
    raw = _get(host, "/completion", payload)
    elapsed = time.monotonic() - start
    out = raw["tokens"]
    reason = raw["stop_type"]
    row = {
        "id": task["id"],
        "kind": task["kind"],
        "arm": task["arm"],
        "format": task["format"],
        "seed": task["seed"],
        "messages_sha256": _hash_object(task["messages"]),
        "rendered_prompt": text,
        "input_ids": ids,
        "output_ids": out,
        "completion": raw["content"],
        "stop_reason": reason,
        "input_tokens": len(ids),
        "output_tokens": len(out),
        "native_tokens_predicted": raw["tokens_predicted"],
        "native_tokens_evaluated": raw["tokens_evaluated"],
        "context_truncated": raw["truncated"],
        "native_timings": raw["timings"],
        "elapsed_seconds": elapsed,
        "sampling": {**settings, "seed": task["seed"]},
        "native_stop": raw["stop"],
        "native_stopping_word": raw["stopping_word"],
        "native_generation_settings": raw["generation_settings"],
    }
    return row


def _verify_row(task, row, settings=SAMPLING):
    if any(row[k] != task[k] for k in ("id", "kind", "arm", "format", "seed")) or row[
        "messages_sha256"
    ] != _hash_object(task["messages"]):
        raise ValueError("Raw generation row differs from frozen cell")
    if row["sampling"] != {**settings, "seed": task["seed"]}:
        raise ValueError("Row used different requested sampling settings")
    native = row["native_generation_settings"]
    if any(native.get(k) != row["sampling"][k] for k in ("seed", "n_predict", "top_k")):
        raise ValueError("Native sampler did not use the frozen seed, token cap or top-k")
    for k in ("top_p", "temperature", "min_p", "repeat_penalty"):
        if not math.isclose(native[k], settings[k], abs_tol=1e-6):
            raise ValueError(f"Native sampler changed {k}")
    if (
        not row["native_stop"]
        or row["context_truncated"]
        or row["stop_reason"] not in ("eos", "limit")
        or row["native_stopping_word"]
        or not isinstance(row["completion"], str)
        or not row["input_ids"]
        or row["input_tokens"] != len(row["input_ids"])
        or row["native_tokens_evaluated"] != row["input_tokens"]
        or row["output_tokens"] != len(row["output_ids"])
        or not 0 <= row["output_tokens"] <= settings["n_predict"]
        or row["native_tokens_predicted"] - row["output_tokens"] not in (0, 1)
        or row["stop_reason"] == "limit"
        and row["native_tokens_predicted"] != settings["n_predict"]
    ):
        raise ValueError("Native prompt length, returned tokens or termination record is inconsistent")


def generate(requests_path, model, runtime, output, resume=False):
    requests = _requests(requests_path)
    hardware = _runtime_info(model, runtime)
    identity = {"experiment": EXPERIMENT, "requests_sha256": _digest(requests_path), "preflight": hardware}
    if output.exists():
        if not resume:
            raise FileExistsError("The trace exists; resume can only visit previously unstarted cells")
        trace = json.loads(output.read_bytes())
        if any(trace[k] != v for k, v in identity.items()):
            raise ValueError("Cannot resume a different request file or runtime")
    else:
        trace = {**identity, "started_utc": _utc(), "allocations": [], "attempts": [], "rows": []}
    attempted = {r["id"] for r in trace["attempts"]}
    if len(attempted) != len(trace["attempts"]):
        raise ValueError("Repeated prior assignment in the generation record")
    pending = [t for t in requests["tasks"] if t["id"] not in attempted]
    if not pending:
        return trace
    log = output.with_name(f"{output.stem}-runtime-{len(trace['allocations']) + 1}.log")
    alloc = {"log": log.name, "started_utc": _utc()}
    trace["allocations"].append(alloc)
    trace["status"] = "running"
    _save(output, trace)
    try:
        with _server(model, runtime, log) as (host, flags):
            alloc["server_flags"] = flags
            for task in pending:
                text, ids = _prompt(host, task["messages"])
                a = {"id": task["id"], "started_utc": _utc(), "status": "started"}
                trace["attempts"].append(a)
                _save(output, trace)
                row = _decode(host, task, text, ids)
                trace["rows"].append(row)
                a.update(status="returned", ended_utc=_utc())
                _save(output, trace)
                _verify_row(task, row)
                logger.info("%s %s %s tokens", task["id"], row["stop_reason"], row["output_tokens"])
        trace["status"] = "complete" if len(trace["rows"]) == len(requests["tasks"]) else "complete_with_missing"
    except BaseException as exc:
        alloc["error"] = f"{type(exc).__name__}: {exc}"
        trace["status"] = "interrupted"
        raise
    finally:
        alloc["ended_utc"] = _utc()
        if log.exists():
            alloc["log_sha256"] = _digest(log)
        _save(output, trace)
    return trace


def preflight(model, runtime, output):
    if output.exists():
        raise FileExistsError("Choose a fresh provenance file for this synthetic runtime check")
    record = _runtime_info(model, runtime)
    log = output.with_suffix(".log")
    task = {
        "id": "synthetic_runtime_only",
        "kind": "preflight",
        "format": "text",
        "arm": "probe",
        "seed": 73,
        "messages": [
            {"role": "system", "content": "Answer briefly."},
            {"role": "user", "content": "Write the word cobalt."},
        ],
    }
    with _server(model, runtime, log) as (host, flags):
        text, ids = _prompt(host, task["messages"])
        settings = {**SAMPLING, "n_predict": 12}
        row = _decode(host, task, text, ids, settings)
        record.update(task=task, row=row, cpu_server_flags=flags)
    record["log_sha256"] = _digest(log)
    _save(output, record)
    _verify_row(task, row, settings)
    return record


def audit(requests_path, trace_path, output):
    req = _requests(requests_path)
    trace = json.loads(trace_path.read_bytes())
    if trace["requests_sha256"] != _digest(requests_path) or trace["preflight"]["checkpoint"] != CHECKPOINT:
        raise ValueError("Trace provenance differs from the prepared task and model")
    assigned = {t["id"]: t for t in req["tasks"]}
    returned = {r["id"]: r for r in trace["rows"]}
    observed = [a["id"] for a in trace["attempts"]]
    if (
        len(returned) != len(trace["rows"])
        or len(set(observed)) != len(observed)
        or observed != list(assigned)[: len(observed)]
        or not returned.keys() <= set(observed)
    ):
        raise ValueError("Unassigned, duplicate or reordered turns in expected first-attempt trace")
    cells, groups = {}, {}
    for key, task in assigned.items():
        group = "/".join(task[k] for k in ("kind", "arm", "format"))
        totals = groups.setdefault(
            group,
            {
                "assigned": 0,
                "returned": 0,
                "json_syntax": 0,
                "outer_shape": 0,
                "valid": 0,
                "faithful": 0,
                "new_kernel": 0,
            },
        )
        totals["assigned"] += 1
        if key not in returned:
            cells[key] = {"returned": False, "started": key in observed}
            continue
        row = returned[key]
        _verify_row(task, row)
        checked = check_answer(task, row["completion"], req["catalog"])
        cells[key] = {"returned": True, "stop_reason": row["stop_reason"], **checked}
        totals["returned"] += 1
        for metric in ("json_syntax", "outer_shape", "valid", "faithful", "new_kernel"):
            totals[metric] += checked[metric] is True
    result = {
        "experiment": EXPERIMENT,
        "requests_sha256": _digest(requests_path),
        "trace_sha256": _digest(trace_path),
        "cells": cells,
        "groups": groups,
    }
    _save(output, result)
    return result


def format_meanings(requests_path, trace_path, strict_path, output):
    """Replay supplied-intent controls under the construction grammar, preserving their original JSON and order."""
    req = _requests(requests_path)
    trace = json.loads(trace_path.read_bytes())
    strict = json.loads(strict_path.read_bytes())
    if strict["requests_sha256"] != _digest(requests_path) or strict["trace_sha256"] != _digest(trace_path):
        raise ValueError("The strict audit must cover the same request bytes and raw trace")
    rows = {r["id"]: r for r in trace["rows"]}
    cells, groups, discrepancies = {}, {}, []
    for task in req["tasks"]:
        if task["kind"] != "format":
            continue
        key = task["id"]
        group = f"{task['arm']}/{task['format']}"
        counts = groups.setdefault(
            group,
            dict.fromkeys(
                (
                    "assigned",
                    "returned",
                    "eligible_json_and_outer_shape",
                    "strict_accepted",
                    "strict_faithful",
                    "expanded_grammar_valid",
                    "expanded_meaning_equivalent",
                ),
                0,
            ),
        )
        counts["assigned"] += 1
        if key not in rows:
            cells[key] = {"returned": False}
            continue
        row = rows[key]
        _verify_row(task, row)
        original = strict["cells"][key]
        broader = check_answer({**task, "arm": "construction"}, row["completion"], req["catalog"])
        eligible = bool(original["json_syntax"] and original["outer_shape"])
        record = {
            "returned": True,
            "eligible_json_and_outer_shape": eligible,
            "strict_accepted": original["valid"],
            "strict_faithful": original["faithful"],
            "expanded_grammar_valid": broader["valid"] if eligible else None,
            "expanded_meaning_equivalent": broader["faithful"] if eligible else None,
        }
        for name, value in record.items():
            counts[name] += value is True
        cells[key] = record
        if record["expanded_meaning_equivalent"] and not record["strict_faithful"]:
            discrepancies.append(
                {
                    "id": key,
                    "original_error": original["error"],
                    "raw_completion": row["completion"],
                    "expected": task["expected"],
                    "ordered_expansion": broader["expanded"],
                }
            )
    result = {
        "analysis": "Exploratory exact ordered expansion of the unedited known-intent responses",
        "criterion": "Valid JSON and the assigned outer format, followed by exact equality to the expanded supplied feature triple under the construction grammar.",
        "requests_sha256": _digest(requests_path),
        "trace_sha256": _digest(trace_path),
        "strict_audit_sha256": _digest(strict_path),
        "cells": cells,
        "groups": groups,
        "strict_vs_expanded_discrepancies": discrepancies,
    }
    _save(output, result)
    return result


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--card", type=Path, required=True)
    prepare.add_argument("--catalog", type=Path, required=True)
    for action in ("preflight", "generate", "audit", "format-meanings"):
        p = commands.add_parser(action)
        if action != "preflight":
            p.add_argument("--requests", required=True, type=Path)
        if action in ("preflight", "generate"):
            p.add_argument("--model", required=True, type=Path)
            p.add_argument("--runtime", required=True, type=Path)
        else:
            p.add_argument("--generations", required=True, type=Path)
        if action == "generate":
            p.add_argument("--resume", action="store_true")
        if action == "format-meanings":
            p.add_argument("--strict-audit", required=True, type=Path)
    for p in commands.choices.values():
        p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        batch = build_requests(json.loads(args.card.read_bytes()), json.loads(args.catalog.read_bytes()))
        if args.output.exists() and json.loads(args.output.read_bytes()) != batch:
            raise ValueError("A different request freeze already exists at the output path")
        _save(args.output, batch)
    elif args.command == "preflight":
        preflight(args.model, args.runtime, args.output)
    elif args.command == "generate":
        generate(args.requests, args.model, args.runtime, args.output, args.resume)
    elif args.command == "audit":
        audit(args.requests, args.generations, args.output)
    else:
        format_meanings(args.requests, args.generations, args.strict_audit, args.output)


if __name__ == "__main__":
    main()
