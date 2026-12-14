"""Freeze and run matched unconditioned and training-residual-conditioned feature proposals."""

import argparse
import fcntl
import hashlib
import json
import logging
from functools import partial
from pathlib import Path

import pandas as pd
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from competition.forecast_pilot import domain_generation as domain
from competition.forecast_pilot import kernel_generation as native
from competition.forecast_pilot.domain_formulas import compile_feature
from competition.forecast_pilot.suite_data import CARDS

logger = logging.getLogger(__name__)
EXPERIMENT = "ten_task_feature_generation_v1"
TASKS = ("auto", "abalone", "wine", "forest", "power", "yacht", "building", "appliances", "traffic", "co2")
ARMS = ("qwen", "conditioned")
INPUT_LIMIT = 3072
SAMPLING = {**native.SAMPLING, "n_predict": 192}
TOKENIZER_HASHES = {
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "a62ff0a2472a0fa1b8eaabcb57c59b58afa42a22831dc141400b6e0cf2b65ce3",
    "generation_config.json": "835fffe355c9438e7a25be099b3fccaa98350b83451f9fd2d99512e74f1ade48",
}
SYSTEM = "Design useful scalar features for Lasso. Return only a JSON array of up to three formula strings."
INSTRUCTION = (
    "Use only the exact input identifiers shown. Suggest distinct new features that could add information "
    "beyond raw Lasso and also beyond a full generic feature library. Use finite numeric literals within ±10000, "
    "parentheses, + - * / and unary sq,pos,abs,log,sqrt,exp,sin,cos. Division is protected. "
    "log clips its input positive, sqrt clips at zero, and exp is bounded. Use 3.14159 for pi, and sq for squares. "
    "Each formula has at most 63 nodes and depth 12."
)
EXAMPLE = 'Unrelated format examples: wall area ["width*height"], tank emptying time ["volume/flow"].'


def public_cards(cards):
    if any(name not in cards for name in TASKS):
        raise ValueError("All ten static task cards are required")
    selected = {}
    for name in TASKS:
        card = cards[name]
        inputs = card["inputs"]
        if (
            not isinstance(inputs, dict)
            or not inputs
            or not all(isinstance(k, str) and k.isidentifier() for k in inputs)
        ):
            raise ValueError(f"Expected an ordered input-name dictionary for {name}")
        if not all(isinstance(card[k], str) and card[k].strip() for k in ("title", "description")):
            raise ValueError(f"Missing public title or description for {name}")
        selected[name] = {"title": card["title"], "description": card["description"], "inputs": inputs}
    return selected


def _diagnostics(arm, source):
    if arm not in ARMS or (source is None) != (arm == "qwen"):
        raise ValueError("Supply training diagnostics exactly for the conditioned arm")
    if source is None:
        return None, {}
    record = json.loads(source, parse_constant=native._not_finite, object_pairs_hook=native._unique_object)
    if (
        not isinstance(record, dict)
        or record.get("schema") != "suite_training_residuals_v1"
        or not isinstance(record.get("tasks"), dict)
        or set(record["tasks"]) != set(TASKS)
        or not all(isinstance(s, dict) and s for s in record["tasks"].values())
    ):
        raise ValueError("Expected one compact training-only residual summary for each assigned task")
    return {"source_sha256": hashlib.sha256(source.encode()).hexdigest(), "source_text": source}, record["tasks"]


def build_requests(arm, cards, diagnostics_source=None):
    public = public_cards(cards)
    provenance, diagnostics = _diagnostics(arm, diagnostics_source)
    assignments = []
    for seed in domain.SEEDS:
        for task, card in public.items():
            inputs = json.dumps(card["inputs"], ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            parts = [
                card["title"],
                card["description"],
                "Exact input identifiers with their meanings and units: " + inputs,
                INSTRUCTION,
                EXAMPLE,
            ]
            if arm == "conditioned":
                parts.append(
                    "Training-only cross-fitted raw Lasso residual summary: " + native._canonical(diagnostics[task])
                )
            messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(parts)}]
            assignments.append(
                {
                    "id": f"{task}/{arm}/{seed}",
                    "kind": task,
                    "arm": arm,
                    "format": "array",
                    "seed": seed,
                    "messages": messages,
                    "messages_sha256": native._hash_object(messages),
                }
            )
    card_bytes = json.dumps(public, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    return {
        "experiment": EXPERIMENT,
        "arm": arm,
        "checkpoint": native.CHECKPOINT,
        "runtime": native.RUNTIME,
        "sampling": SAMPLING,
        "task_cards": public,
        "task_cards_sha256": hashlib.sha256(card_bytes).hexdigest(),
        "diagnostics": provenance,
        "tasks": assignments,
    }


def prepare(arm, output, diagnostics=None):
    if (arm == "conditioned") != (diagnostics is not None):
        raise ValueError("A diagnostics file is required only for the conditioned arm")
    source = diagnostics.read_bytes().decode("utf-8") if diagnostics is not None else None
    return domain.prepare(output, partial(build_requests, arm, CARDS, source))


def _builder(path):
    persisted = json.loads(path.read_bytes())
    provenance = persisted["diagnostics"]
    source = None if provenance is None else provenance["source_text"]
    return partial(build_requests, persisted["arm"], CARDS, source)


def generate(requests, model, runtime, output, resume=False):
    output.parent.mkdir(parents=True, exist_ok=True)
    # Both arm directories share a parent in a study. Hold the lease until the native server has exited.
    lease = output.parent.parent / ".suite-native-cpu.lock"
    with lease.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another arm of this study is using the local CPU server") from exc
        return domain.generate(
            requests, model, runtime, output, resume, build=_builder(requests), input_limit=INPUT_LIMIT
        )


def save_bank(requests, generations, output, audit_output):
    if len({p.resolve() for p in (requests, generations, output, audit_output)}) != 4:
        raise ValueError("Keep the four input and output paths distinct")
    req, checksum = domain.frozen(requests, _builder(requests))
    rows = domain.verified_rows(req, checksum, json.loads(generations.read_bytes()))
    arm = req["arm"]
    bank = {name: {arm: []} for name in TASKS}
    audits = {}
    for task in req["tasks"]:
        name = task["kind"]
        row = rows.get(task["id"])
        if row is None:
            checked = {"error": "Missing native reply", "strings": [], "slots": []}
        else:
            checked = domain.parse_slots(row["completion"])
            if row.get("slot_audit", checked) != checked:
                raise ValueError("Stored formula slots disagree with the raw reply")
        bank[name][arm].append(checked["strings"])
        empty = pd.DataFrame(columns=req["task_cards"][name]["inputs"], dtype=float)
        slot_audit = []
        for slot in checked["slots"]:
            error = slot["error"]
            if error is None:
                try:
                    compile_feature(slot["value"], empty)
                except ValueError as exc:
                    error = str(exc)
            slot_audit.append({**slot, "error": error})
        audits[task["id"]] = {"outer_error": checked["error"], "slots": slot_audit}
    native._save(output, bank)
    native._save(
        audit_output,
        {
            "experiment": EXPERIMENT,
            "arm": arm,
            "requests_sha256": checksum,
            "trace_sha256": native._digest(generations),
            "bank_sha256": native._digest(output),
            "rows": audits,
        },
    )
    return bank


def verify_tokens(requests, generations, assets, output):
    """Replay every returned turn with the independently pinned upstream Qwen tokenizer and chat template."""
    if output.resolve() in {p.resolve() for p in (requests, generations, *(assets / k for k in TOKENIZER_HASHES))}:
        raise ValueError("The verification receipt needs a separate output path")
    hashes = {name: native._digest(assets / name) for name in TOKENIZER_HASHES}
    if hashes != TOKENIZER_HASHES:
        raise ValueError("Public tokenizer files differ from the pinned upstream revision")
    req, checksum = domain.frozen(requests, _builder(requests))
    rows = domain.verified_rows(req, checksum, json.loads(generations.read_bytes()))
    tokenizer = Tokenizer.from_file(str(assets / "tokenizer.json"))
    template = json.loads((assets / "tokenizer_config.json").read_bytes())["chat_template"]
    chat = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(template)
    eos = json.loads((assets / "generation_config.json").read_bytes())["eos_token_id"]
    eos = set(eos if isinstance(eos, list) else [eos])
    verified = {}
    for task in req["tasks"]:
        row = rows.get(task["id"])
        if row is None:
            continue
        rendered = chat.render(messages=task["messages"], add_generation_prompt=True, enable_thinking=False)
        input_ids = tokenizer.encode(rendered, add_special_tokens=False).ids
        ids = row["output_ids"]
        if (
            rendered != row["rendered_prompt"]
            or input_ids != row["input_ids"]
            or row["native_tokens_evaluated"] != len(input_ids)
            or row["native_tokens_predicted"] != len(ids)
            or tokenizer.decode(ids, skip_special_tokens=True) != row["completion"]
            or row["native_generation_settings"]["samplers"] != req["sampling"]["samplers"]
            or (bool(ids) and ids[-1] in eos) != (row["stop_reason"] == "eos")
            or eos.intersection(ids[:-1])
        ):
            raise ValueError(f"Native turn differs from the upstream token replay for {task['id']}")
        verified[task["id"]] = {
            "input_tokens": len(input_ids),
            "output_tokens": len(ids),
            "last_token_id": ids[-1] if ids else None,
            "stop_reason": row["stop_reason"],
        }
    receipt = {
        "arm": req["arm"],
        "requests_sha256": checksum,
        "trace_sha256": native._digest(generations),
        "upstream_revision": req["checkpoint"]["revision"],
        "public_asset_hashes": hashes,
        "upstream_eos_ids": sorted(eos),
        "assigned": len(req["tasks"]),
        "returned": len(verified),
        "cells": verified,
    }
    native._save(output, receipt)
    return receipt


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    prep = subs.add_parser("prepare")
    prep.add_argument("--arm", choices=ARMS, required=True)
    prep.add_argument("--diagnostics", type=Path)
    gen = subs.add_parser("generate")
    gen.add_argument("--model", type=Path, required=True)
    gen.add_argument("--runtime", type=Path, required=True)
    gen.add_argument("--resume", action="store_true", help="Generate only previously unstarted assignments.")
    bank = subs.add_parser("bank")
    bank.add_argument("--generations", type=Path, required=True)
    bank.add_argument("--audit-output", type=Path, required=True)
    verify = subs.add_parser("verify-tokens")
    verify.add_argument("--generations", type=Path, required=True)
    verify.add_argument("--assets", type=Path, required=True)
    for name, cmd in subs.choices.items():
        if name != "prepare":
            cmd.add_argument("--requests", type=Path, required=True)
        cmd.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    if a.command == "prepare":
        logger.info("Requests SHA256 %s", prepare(a.arm, a.output, a.diagnostics))
    elif a.command == "generate":
        generate(a.requests, a.model, a.runtime, a.output, a.resume)
    elif a.command == "bank":
        save_bank(a.requests, a.generations, a.output, a.audit_output)
    else:
        verify_tokens(a.requests, a.generations, a.assets, a.output)


if __name__ == "__main__":
    main()
