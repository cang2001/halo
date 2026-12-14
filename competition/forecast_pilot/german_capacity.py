"""Replay six German formula prompts per checkpoint, using 2016 for selection and 2017 as development."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import pandas as pd

from competition.forecast_pilot import german_capacity_models as frozen
from competition.forecast_pilot import german_evaluation as ev
from competition.forecast_pilot import german_prices as gp
from competition.forecast_pilot import german_prompt_check as check
from competition.forecast_pilot.diagnostic_grammar import parse_expression
from competition.forecast_pilot.diagnostic_scores import _message_digest
from competition.forecast_pilot.headroom_uncertainty import paired_block_gain

ARMS = ("fixed", "revised")
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"


def _load(path):
    return json.loads(path.read_bytes())


def _verify_row(row, task, spec, request):
    ticket = task["id"]
    template, prefill = frozen.native_generation(spec["label"])
    if (
        row["messages"] != task["messages"]
        or row["original_messages_sha256"] != task["messages_sha256"]
        or row["messages_sha256"] != _message_digest(task["messages"])
        or task["messages_sha256"] != row["messages_sha256"]
        or row["hub_id"] != spec["hub_id"]
        or row["revision"] != spec["revision"]
        or row["mode"] != "hard"
        or row["seed"] != request["seed"]
        or row["has_external"] is not True
        or row.get("source_choice_id") is not None
        or row["max_new_tokens"] != request["sampling"]["max_new_tokens"]
        or row.get("chat_template_kwargs") != template
        or row.get("assistant_prefill") != prefill
        or not isinstance(row["completion"], str)
    ):
        raise ValueError(f"Frozen prompt, checkpoint, source or grammar differs at {spec['label']}/{ticket}")
    inputs, outputs, eos = row["input_ids"], row["output_ids"], row["eos_token_ids"]
    if (
        not isinstance(inputs, list)
        or not isinstance(outputs, list)
        or not isinstance(eos, list)
        or not inputs
        or not eos
        or len(set(eos)) != len(eos)
        or len(inputs) != row["input_tokens"]
        or not 0 < len(outputs) == row["output_tokens"] <= row["max_new_tokens"]
        or any(type(i) is not int or i < 0 for i in [*inputs, *outputs, *eos])
        or any(token in eos for token in outputs[:-1])
    ):
        raise ValueError(f"Invalid input, output or EOS token receipt for {spec['label']}/{ticket}")
    ended = outputs[-1] in eos
    reason = "eos" if ended else "length" if len(outputs) == row["max_new_tokens"] else "time_limit"
    if row["ended_eos"] is not ended or row["truncated"] is not (not ended) or row["finish_reason"] != reason:
        raise ValueError(f"Termination differs from actual output IDs at {spec['label']}/{ticket}")
    if not isinstance(row["seconds"], (float, int)) or not math.isfinite(row["seconds"]) or row["seconds"] < 0:
        raise ValueError(f"Invalid decode duration for {spec['label']}/{ticket}")
    try:
        expr = parse_expression(row["completion"], True)
    except ValueError:
        expr = None
    if row["expression"] != expr or (row["parse_error"] is None) != (expr is not None):
        raise ValueError(f"Saved formula parse differs from frozen grammar at {spec['label']}/{ticket}")


def _stage_request(requests, requests_hash, trace, receipt_path):
    labels = [m["label"] for m in trace["models"]]
    roster = [m for m in requests["models"] if m["label"] in labels]
    order = [o for o in requests["order"] if o["model"] in labels]
    if not labels or trace["models"] != roster or trace["order"] != order:
        raise ValueError("Native allocation must name an ordered subset of full frozen checkpoint blocks")
    projection = {**requests, "models": roster, "order": order}
    if trace["requests_sha256"] != requests_hash:
        stage_path = receipt_path.parent / "requests.json"
        if (
            not stage_path.is_file()
            or gp.digest(stage_path) != trace["requests_sha256"]
            or _load(stage_path) != projection
        ):
            raise ValueError("Native stage request bytes do not match its digest and projection of the frozen batch")
    return projection


def _verify_order(stage, trace, loads):
    labels = [m["label"] for m in stage["models"]]
    if list(loads) != labels[: len(loads)]:
        raise ValueError("Unexpected or reordered model-load evidence")
    declared = [(r["model"], r["task_id"], r["mode"]) for r in stage["order"]]
    actual = [(r["model"], r["task_id"], r["mode"]) for r in trace["rows"]]
    seen = set(actual)
    if len(seen) != len(actual) or actual != [key for key in declared if key in seen]:
        raise ValueError("Native first attempts must form a genuine prefix per model in the frozen checkpoint order")
    failed = {label for label, load in loads.items() if load.get("status") == "failed"}
    if any(not loads[label].get("error") or not loads[label].get("stage") for label in failed):
        raise ValueError("A skipped or failed checkpoint requires its genuine failure stage and error")
    terminal = trace["status"] in {"complete", "complete_with_failures"}
    if terminal and (len(loads) != len(labels) or bool(failed) != (trace["status"] == "complete_with_failures")):
        raise ValueError("Terminal status is inconsistent with completed or failed model loads")
    for i, label in enumerate(labels):
        expected = [cell for cell in declared if cell[0] == label]
        returned = [cell for cell in actual if cell[0] == label]
        if returned != expected[: len(returned)] or (
            len(returned) != len(expected) and (terminal or i + 1 < len(loads)) and label not in failed
        ):
            raise ValueError(f"A genuine prefix or explicit checkpoint failure is required before passing {label}")
        if terminal and label not in failed and loads[label].get("status") != "released":
            raise ValueError(f"Completed stage lacks a released load at {label}")


def verified_generations(requests_path: Path, receipt_paths: list[Path]):
    """Recover unique first attempts from terminal native receipts, preserving every returned non-EOS row."""
    requests = _load(requests_path)
    frozen.validate_capacity(requests)
    if gp.digest(frozen.SOURCE) != frozen.FROZEN_SHA or requests["tasks"] != _load(frozen.SOURCE)["tasks"]:
        raise ValueError("The six task objects must match the pinned original/revised German requests")
    requests_hash = gp.digest(requests_path)
    task_index = {task["id"]: task for task in requests["tasks"]}
    spec_index = {m["label"]: m for m in requests["models"]}
    observed, receipts, seen_calls, native_eos = {}, [], set(), {}
    if not receipt_paths:
        raise ValueError("Supply at least one native allocation receipt")
    for path in receipt_paths:
        trace = _load(path)
        stage = _stage_request(requests, requests_hash, trace, path)
        keys = ("experiment", "sampling", "chat_template_kwargs", "seed")
        if (
            any(trace.get(k) != stage[k] for k in keys)
            or trace.get("device") != "cuda:0"
            or trace.get("image") != IMAGE
        ):
            raise ValueError("Native allocation differs from the pinned experiment, settings, GPU placement or image")
        if trace.get("status") not in {"complete", "complete_with_failures", "interrupted"}:
            raise ValueError("Only terminal native generation receipts may be scored")
        call = trace.get("call_id")
        if call is not None and (not isinstance(call, str) or not call or call in seen_calls):
            raise ValueError("Missing or duplicate native allocation identity")
        if call is not None:
            seen_calls.add(call)
        rows = trace["rows"]
        loads = {m["label"]: m for m in trace["model_loads"]}
        if len(loads) != len(trace["model_loads"]) or any(
            label not in {m["label"] for m in stage["models"]}
            or any(loads[label].get(k) != spec_index[label][k] for k in ("hub_id", "revision"))
            for label in loads
        ):
            raise ValueError("Unexpected, duplicated or unpinned native model load")
        _verify_order(stage, trace, loads)
        if rows:
            preflight = trace.get("preflight") or {}
            if (
                not call
                or trace.get("dtype") != "torch.bfloat16"
                or preflight.get("dtype") != "torch.bfloat16"
                or preflight.get("device") != "cuda:0"
                or preflight.get("gpu_count") != 1
                or "H100" not in str(preflight.get("gpu_name", "")).upper()
                or preflight.get("gpu_compute_capability") != [9, 0]
                or preflight.get("gpu_native_bf16") is not True
            ):
                raise ValueError("Returned rows require a genuine single-H100 BF16 worker preflight")
        for row in rows:
            label, ticket = row["model"], row["task_id"]
            load = loads.get(label, {})
            if (
                load.get("status") not in {"loaded", "released", "failed"}
                or load.get("dtype") != "torch.bfloat16"
                or load.get("device") != "cuda:0"
            ):
                raise ValueError(f"Inconsistent native model-load evidence for {label}")
            if (label, ticket) in observed:
                raise ValueError(f"Duplicate first attempt at {label}/{ticket}; replay may not choose among rerolls")
            _verify_row(row, task_index[ticket], spec_index[label], requests)
            if row["eos_token_ids"] != native_eos.setdefault(label, row["eos_token_ids"]):
                raise ValueError(f"Active EOS IDs changed within checkpoint {label}")
            observed[label, ticket] = row
        receipts.append(
            {
                "sha256": gp.digest(path),
                "requests_sha256": trace["requests_sha256"],
                "call_id": call,
                "status": trace["status"],
                "models": [m["label"] for m in stage["models"]],
                "rows": len(rows),
                "load_status": {label: load.get("status") for label, load in loads.items()},
                "model_failures": {
                    label: {"stage": load["stage"], "error": load["error"]}
                    for label, load in loads.items()
                    if load.get("status") == "failed"
                },
                "error": trace.get("error"),
            }
        )
    return requests, observed, receipts


def _audit_arm(label, arm, rows, inputs, basis):
    earlier, results = {}, {}
    for dimension, _ in gp.DIMENSIONS:
        ticket = f"{arm}_{dimension}"
        row = rows.get((label, ticket))
        if row is None:
            results[ticket] = {
                "returned": False,
                "compiled": None,
                "admitted": None,
                "reasons": ["no returned attempt"],
            }
            continue
        results[ticket] = {
            "returned": True,
            "raw_completion": row["completion"],
            "ended_eos": row["ended_eos"],
            "finish_reason": row["finish_reason"],
            "input_tokens": row["input_tokens"],
            "output_tokens": row["output_tokens"],
            **check.screen(ticket, row["completion"], row["ended_eos"], inputs, basis, earlier),
        }
    returned = [r for r in results.values() if r["returned"]]
    counts = {
        "assigned": len(results),
        "returned": len(returned),
        "missing": len(results) - len(returned),
        "ended_eos": sum(r["ended_eos"] for r in returned),
        "compiled": sum(r["compiled"] for r in returned),
        "non_eos": sum(not r["ended_eos"] for r in returned),
        "varying": sum(r.get("distinct_values", 0) >= 2 for r in returned),
        "distinct_varying_formulas": len({r["formula"] for r in returned if r.get("distinct_values", 0) >= 2}),
        "near_existing": sum(bool(r.get("near_existing")) for r in returned),
        "near_earlier": sum(bool(r.get("near_prior_attempts")) for r in returned),
        "projection_evaluated": sum("relative_projection_error" in r for r in returned),
        "in_design_span": sum(
            r["relative_projection_error"] <= 1e-8 for r in returned if "relative_projection_error" in r
        ),
        "admitted": sum(r["admitted"] for r in returned),
    }
    return {"counts": counts, "tickets": results}


def _daily_sha(path):
    with gzip.open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _development(label, arm, rows, panel, outages, output):
    proposals = {}
    for dimension, _ in gp.DIMENSIONS:
        ticket = f"{arm}_{dimension}"
        row = rows.get((label, ticket))
        # A returned non-EOS attempt is a model failure even if its output ended on an executable substring.
        proposals[ticket] = None if row is None else row["completion"] if row["ended_eos"] else ""
    seen = sum(v is not None for v in proposals.values())
    if seen != len(proposals):
        return (
            None,
            {
                "status": "incomplete_allocated_bank" if seen else "no_returned_attempts",
                "returned": seen,
                "economic_evidence": False,
                "observed_development_comparison": None,
            },
            None,
        )
    daily_path = output / f"{arm}-daily.csv.gz"
    scored = ev.evaluate_german(panel, proposals, dict.fromkeys(proposals, outages), daily_path=daily_path)
    bank = scored["banks"]["cap2"]
    summary = {
        "status": "complete_all_assigned",
        "returned": seen,
        "economic_evidence": True,
        "daily_file": daily_path.name,
        "daily_decompressed_sha256": _daily_sha(daily_path),
        "selected_strategy": bank["selected"]["qwen"],
        "same_source_control": bank["selected_same_source_control"],
        "selected_qwen_ticket": bank["selected_qwen_ticket"],
        "observed_development_comparison": scored["comparisons"][bank["qwen_vs_same_source_control"]],
    }
    daily = pd.read_csv(daily_path, parse_dates=["day"], float_precision="round_trip")
    chosen = daily.loc[(daily["mode"] == "cap2") & (daily["method"] == bank["selected"]["qwen"])]
    chosen = chosen.set_index("day")[["mse", "mae"]]
    expected = pd.date_range(ev.FOLDS[0][0], ev.FOLDS[-1][1], freq="D")
    if not chosen.index.equals(expected):
        raise ValueError("The selected strategy must score every one of the 364 shared development days")
    return scored, summary, chosen


def _matched(left, right, audits, daily):
    label_a, arm_a = left
    label_b, arm_b = right
    a, b = audits[label_a]["arms"][arm_a]["tickets"], audits[label_b]["arms"][arm_b]["tickets"]
    decisions = {}
    for dim, _ in gp.DIMENSIONS:
        ra, rb = a[f"{arm_a}_{dim}"], b[f"{arm_b}_{dim}"]
        decisions[dim] = {"reference_admitted": ra["admitted"], "candidate_admitted": rb["admitted"]}
    counts = {"paired": 0, "wins": 0, "losses": 0, "ties": 0}
    for values in decisions.values():
        before, after = values["reference_admitted"], values["candidate_admitted"]
        if before is not None and after is not None:
            counts["paired"] += 1
            counts["ties" if before == after else "wins" if after else "losses"] += 1
    comparison = {
        "reference": left,
        "candidate": right,
        "prompt_pairs": decisions,
        "counts": counts,
        "development": None,
    }
    if daily[left] is None or daily[right] is None:
        return comparison
    stats = []
    for start, end in (*ev.FOLDS, (ev.FOLDS[0][0], ev.FOLDS[-1][1])):
        period = {"dates": [start, end]}
        for metric in ("mse", "mae"):
            before = daily[left].loc[start:end, [metric]]
            after = daily[right].loc[start:end, [metric]]
            if before[metric].sum() == 0:
                period[metric] = {"gain": None, "lower": None, "upper": None, "undefined_draws": 10_000}
            else:
                interval = paired_block_gain(after, before, [28], draws=10_000, seed=20261207)
                period[metric] = {"gain": interval["gain"], **interval["intervals"][0]}
        stats.append(period)
    comparison["development"] = {"folds": stats[:2], "pooled": stats[2]}
    return comparison


def score_capacity(requests_path: Path, receipt_paths: list[Path], cache: Path, output: Path) -> dict:
    """Score all assigned checkpoints and both prompt wordings with frozen, independent selection per three-ticket bank."""
    requests, rows, receipts = verified_generations(requests_path, receipt_paths)
    complete_arm = any(
        all((spec["label"], f"{arm}_{dimension}") in rows for dimension, _ in gp.DIMENSIONS)
        for spec in requests["models"]
        for arm in ARMS
    )
    panel, sources = gp.load_data(cache, ev.FOLDS[-1][1] if complete_arm else ev.DESIGN_END)
    design = panel.loc[: ev.DESIGN_END]
    inputs = ev._inputs(design, sources["outages"].loc[: ev.DESIGN_END])
    basis = ev._enriched(inputs)
    control = check.screen("control", check.CONTROL, True, inputs, basis, {})
    audits, daily = {}, {}
    output.mkdir(parents=True, exist_ok=True)
    for spec in requests["models"]:
        label = spec["label"]
        destination = output / label
        destination.mkdir(exist_ok=True)
        record = {"model": spec, "arms": {}, "development_file": f"{label}/development.json"}
        template, prefill = frozen.native_generation(label)
        record["native_rendering"] = {"chat_template_kwargs": template, "assistant_prefill": prefill}
        audits[label] = record
        developments = {}
        for arm in ARMS:
            audit = _audit_arm(label, arm, rows, inputs, basis)
            scored, summary, daily[label, arm] = _development(label, arm, rows, panel, sources["outages"], destination)
            record["arms"][arm] = {**audit, "development": summary}
            developments[arm] = scored
        gp.write_json(
            destination / "development.json",
            {
                "model": spec,
                "evaluation": "previously inspected German 2017 development folds",
                "arms": developments,
            },
        )
        record["development_sha256"] = gp.digest(destination / "development.json")
    pairs = [((small, arm), (large, arm)) for small, large in frozen.COMPARISONS for arm in ARMS]
    pairs.extend(((label, "fixed"), (label, "revised")) for label, _, _ in frozen.MODEL_SPECS)
    results = {
        "experiment": frozen.EXPERIMENT,
        "requests_sha256": gp.digest(requests_path),
        "frozen_six_prompts_sha256": frozen.FROZEN_SHA,
        "native_receipts": receipts,
        "design_end": ev.DESIGN_END,
        "design_hours": len(design),
        "forecast_inputs_sha256": {
            "published_lear_and_prices": gp.FILES["DE.csv"][1],
            "issued_load_and_renewables": gp.FILES["inputs_DE.csv"][1],
            "prior_morning_outage_event_counts_source": gp.OUTAGE_PROVENANCE["sha256"],
        },
        "selection": "Each model and wording uses its own 2016-only validation ranking. The 2017 folds are reused development.",
        "baseline_columns": list(basis),
        "assistant_control": {"formula_json": check.CONTROL, **control},
        "models": audits,
        "comparisons": [_matched(a, b, audits, daily) for a, b in pairs],
    }
    gp.write_json(output / "scorecard.json", results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, action="append", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    score_capacity(args.requests, args.receipt, args.cache, args.output)
