"""Compare slot-level and whole-set repairs of the same archived Qwen feature proposals."""

import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from competition.forecast_pilot.evaluation import ForecastEvaluator
from competition.forecast_pilot.pilot import (
    DEVELOPMENT_END,
    data_digest,
    input_digests,
    read_json,
    record_sources,
    write_json,
)
from competition.forecast_pilot.selective_repair import apply_repairs, repair_plan
from competition.forecast_pilot.selective_requests import REFERENCE_DIR, SELECTIVE_EXPERIMENT, build_selective_requests
from competition.forecast_pilot.sources import formula, load_external, load_returns
from competition.forecast_pilot.validity_scores import HEADER, IDENTITY, _forecast_metrics, _real_check

SAMPLING = {"temperature": 0.7, "top_p": 0.9, "top_k": 20, "do_sample": True, "max_new_tokens": 512}
POLICIES = ("original_whole", "first_valid_only", "original_partial", "selective_strict", "selective_partial")


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verified_replies(requests, trace, digest):
    expected = {
        **HEADER,
        "experiment": SELECTIVE_EXPERIMENT,
        "requests_sha256": digest,
        "require_bf16": True,
        "reference_requests_sha256": requests["reference_requests_sha256"],
        "reference_generations_sha256": requests["reference_generations_sha256"],
        "sampling": SAMPLING,
    }
    if any(trace.get(k) != v for k, v in expected.items()):
        raise ValueError("The selective trace, sampling settings or reference digests differ from the frozen requests")
    tasks = {t["id"]: t for t in requests["tasks"]}
    rows = {r["id"]: r for r in trace["tasks"]}
    complete = trace.get("status") == "complete"
    if len(rows) != len(trace["tasks"]) or rows.keys() - tasks.keys() or (complete and rows.keys() != tasks.keys()):
        raise ValueError("Duplicate, unexpected or omitted selective generation ID")
    if rows or complete:
        preflight = trace.get("preflight", {})
        if (
            trace.get("dtype") != "torch.bfloat16"
            or preflight.get("dtype") != "torch.bfloat16"
            or not all(preflight.get(k) is True for k in ("cpu_native_bf16", "mkldnn_available", "mkldnn_enabled"))
        ):
            raise ValueError("Reported selective calls require the recorded native bfloat16 CPU preflight")
    replies = {}
    for task_id, row in rows.items():
        task = tasks[task_id]
        if any(row.get(k) != task[k] for k in (*IDENTITY, "source_symbol")):
            raise ValueError(f"Selective repair changed an assigned task or source for {task_id}")
        turns = row.get("turns", [])
        if len(turns) != 1:
            if not complete and not turns:
                continue
            raise ValueError(f"Expected exactly one selective repair call for {task_id}")
        turn = turns[0]
        messages = [
            *task["initial_messages"],
            {"role": "assistant", "content": task["initial_completion"]},
            {"role": "user", "content": task["repair_feedback"]},
        ]
        if (
            turn.get("kind") != "selective_repair"
            or turn.get("call_id") != f"{task_id}/selective_repair"
            or turn.get("seed") != task["seed"] + 1
            or turn.get("messages") != messages
            or turn.get("sampling") != SAMPLING
        ):
            raise ValueError(f"Selective turn context, seed, call ID or sampling differs for {task_id}")
        ids = turn.get("output_token_ids")
        if (
            not isinstance(turn.get("completion"), str)
            or not isinstance(ids, list)
            or turn.get("output_tokens") != len(ids)
            or len(ids) > 512
        ):
            raise ValueError(f"Missing or inconsistent raw model output for {task_id}")
        replies[task_id] = turn
    return replies


def _row_comparison(plan, merged, old_final):
    """Compare exact original rows at their assigned positions and disclose reordered whole-set rows separately."""
    old_slots = old_final["slots"] if old_final else []
    new_by_slot = {s["slot"]: s for s in merged["slots"]} if merged else {}
    old_by_slot = {s["slot"]: s for s in old_slots}
    rows = []
    for first in plan["slots"]:
        slot = first["slot"]
        old, new = old_by_slot.get(slot), new_by_slot.get(slot)
        if new and first["first_valid"] and (new["origin"] != "locked" or new["final"] != first["first"]):
            raise ValueError(f"Selective merge changed locked slot {slot}")
        rows.append(
            {
                "slot": slot,
                "first": first["first"],
                "first_valid": first["first_valid"],
                "first_error": first["first_error"],
                "original_final_at_same_slot": old["first"] if old else None,
                "original_final_same_slot_valid": bool(old and old["first_valid"]),
                "original_final_same_slot_unchanged": bool(old and old["first"] == first["first"]),
                "original_final_same_formula_anywhere": any(
                    s["first"]["formula"] == first["first"]["formula"] for s in old_slots
                ),
                "original_final_unchanged_anywhere": any(s["first"] == first["first"] for s in old_slots),
                "selective_final": new["final"] if new else None,
                "selective_origin": new["origin"] if new else None,
                "selective_valid": new["final_valid"] if new else None,
                "selective_error": new["error"] if new else None,
            }
        )
    return rows


def _evaluate(features, evaluator, inputs, source_error, baseline, supplied, expanded, source_keys, controls):
    # None is an absent inference. An empty list is an observed decision to fall back to the starting forecast.
    result = {
        "probe_valid": None if features is None else bool(features),
        "design_valid": None,
        "source_controls": source_keys,
        "status": "missing" if features is None else "invalid",
    }
    additions, audit = {}, []
    if features:
        real, _, audit = _real_check(features, inputs, evaluator.dictionary, source_error)
        result.update(design_valid=real["valid"], error=real["error"])
        if real["valid"]:
            try:
                additions = {f["name"]: formula(f["formula"], inputs) for f in audit}
                result["status"] = "scored"
            except (ValueError, TypeError, SyntaxError, OverflowError) as exc:
                result["error"] = str(exc)
        elif real["valid"] is None:
            result["status"] = "missing"
    elif features == []:
        result["design_valid"] = False
    if result["status"] != "scored":
        additions, audit = {}, []
    _forecast_metrics(result, evaluator, baseline, supplied, expanded, additions, audit, controls)
    return result


def _summary(proposals):
    slots = [s for r in proposals for s in r["slot_audit"]]
    initial_good = [s for s in slots if s["first_valid"]]
    initial_bad = [s for s in slots if not s["first_valid"]]
    locked = [s for s in initial_good if s["selective_valid"] is not None]
    attempted = [s for s in initial_bad if s["selective_valid"] is not None]
    summary = {
        "assigned_tasks": len(proposals),
        "actual_selective_calls": sum(r["selective_call_id"] is not None for r in proposals),
        "initial_valid_slots": len(initial_good),
        "initial_invalid_slots": len(initial_bad),
        "selective_lock_opportunities_observed": len(locked),
        "selective_locked_rows_unchanged": sum(s["selective_final"] == s["first"] for s in locked),
        "original_locked_rows_unchanged_at_same_slot": sum(
            s["original_final_same_slot_unchanged"] for s in initial_good
        ),
        "original_locked_rows_unchanged_anywhere": sum(s["original_final_unchanged_anywhere"] for s in initial_good),
        "original_locked_formulas_unchanged_anywhere": sum(
            s["original_final_same_formula_anywhere"] for s in initial_good
        ),
        "selective_invalid_slots_with_reply": len(attempted),
        "selective_invalid_slots_repaired": sum(s["selective_origin"] == "repaired" for s in attempted),
        "original_invalid_positions_with_valid_final_row": sum(
            s["original_final_same_slot_valid"] for s in initial_bad
        ),
        "policies": {},
    }
    for policy in POLICIES:
        records = [r[policy] for r in proposals]
        observed = [v for v in records if v["status"] != "missing"]
        summary["policies"][policy] = {
            "assigned": len(records),
            "resolved": len(observed),
            "missing": len(records) - len(observed),
            "valid_probe_sets": sum(v["probe_valid"] is True for v in records),
            "probe_observed": sum(v["probe_valid"] is not None for v in records),
            "valid_design_sets": sum(v["design_valid"] is True for v in records),
            "design_observed": sum(v["design_valid"] is not None for v in records),
            "scored": sum(v["status"] == "scored" for v in records),
            "baseline_fallbacks_observed": sum(v["status"] == "invalid" for v in records),
            "mean_mse_resolved": mean(v["score"]["mse"] for v in observed) if observed else None,
            "mean_gain_resolved": mean(v["score"]["gain"] for v in observed) if observed else None,
            "mean_gain_assigned_with_baseline_fallback": mean(v["score"]["gain"] for v in records),
            "mean_mse_assigned_with_baseline_fallback": mean(v["score"]["mse"] for v in records),
        }
    return summary


def score_selective(cache, output, reference=REFERENCE_DIR):
    """Replay the archived and selective repairs on the same source snapshots and 2021–2023 forecast dates."""
    cache, output, reference = Path(cache), Path(output), Path(reference)
    requests = read_json(output / "requests.json")
    if requests != build_selective_requests(reference):
        raise ValueError(
            "Selective requests differ from the byte-pinned archived first drafts, source selections or repair plans"
        )
    digest = _sha(output / "requests.json")
    generations = read_json(output / "generations.json")
    replies = _verified_replies(requests, generations, digest)
    original = read_json(reference / "scorecard.json")
    if original.get("requests_sha256") != requests["reference_requests_sha256"]:
        raise ValueError("The archived scorecard does not match the original experiment")
    official = {r["id"]: r for r in original["proposals"]}
    if len(official) != len(original["proposals"]) or official.keys() != {task["id"] for task in requests["tasks"]}:
        raise ValueError("Expected one official whole-set result per archived assignment")
    archived = {r["id"]: r for r in read_json(reference / "generations.json")["tasks"]}
    expected_receipts = {r["url"]: r for r in read_json(reference / "source_receipts.json")}
    catalog = {r["symbol"]: r for r in requests["catalog"]}
    returns = load_returns(cache).loc[:DEVELOPMENT_END]
    digests = input_digests(returns, requests["catalog"])
    market = returns.mean(axis=1)
    evaluators = {k: ForecastEvaluator(returns, k) for k in dict.fromkeys(t["industry"] for t in requests["tasks"])}
    baselines = original["baselines"]
    supplied = {
        k: {name: ev.dictionary[name] for name in ("market_log_rv_5", "downside_log_rv_22")}
        for k, ev in evaluators.items()
    }
    expanded = {k: ev.evaluate(supplied[k]) for k, ev in evaluators.items()}
    for industry, evaluator in evaluators.items():
        reproduced = evaluator.evaluate({})
        archived_base = baselines[industry]["baseline"]
        if any(
            reproduced[k] != archived_base[k] for k in ("n_eval", "evaluation_start", "evaluation_end")
        ) or not math.isclose(reproduced["mse"], archived_base["mse"], rel_tol=1e-6, abs_tol=1e-9):
            raise ValueError(f"Starting Lasso MSE no longer reproduces on the archived dates for {industry}")
    controls = original["same_source_controls"]
    external, source_errors = {}, {}
    for symbol in dict.fromkeys(t["source_symbol"] for t in requests["tasks"] if t["source_symbol"]):
        record = catalog[symbol]
        try:
            external[symbol] = load_external(record, cache, returns.index)
            digests[record["url"]] = data_digest(external[symbol].to_frame())
        except (OSError, ValueError) as exc:
            source_errors[record["url"]] = str(exc)
    if expected_receipts.keys() != digests.keys() | source_errors.keys() or any(
        expected_receipts[url]["effective_sha256"] != value for url, value in digests.items()
    ):
        raise ValueError(
            "The selective comparison requires the original forecast-period observations and source catalog"
        )
    proposals = []
    for task in requests["tasks"]:
        task_id, industry, interface, symbol = (task[k] for k in ("id", "industry", "interface", "source_symbol"))
        ref = official[task_id]
        if any(ref[k] != task[k] for k in IDENTITY) or ref["source_record"] != (catalog[symbol] if symbol else None):
            raise ValueError(f"Archived policy outcome belongs to a different assignment for {task_id}")
        has_source = symbol is not None
        plan = repair_plan(task["initial_completion"], interface, has_source)
        if plan["feedback"] != task["repair_feedback"]:
            raise ValueError(f"Selective diagnostic differs for {task_id}")
        initially = apply_repairs(plan, None, interface, has_source)
        turn = replies.get(task_id)
        merged = apply_repairs(plan, turn["completion"], interface, has_source) if turn else None
        # The official whole-set policy keeps a first pass, otherwise it takes the archived second response.
        old_kind = "features" if ref["first_probe_valid"] else "repair"
        old_turn = next(t for t in archived[task_id]["turns"] if t["kind"] == old_kind)
        try:
            old_plan = repair_plan(old_turn["completion"], interface, has_source)
            old_final = apply_repairs(old_plan, None, interface, has_source)
            old_error = None
        except ValueError as exc:
            old_final, old_error = None, str(exc)
        row = {k: task[k] for k in (*IDENTITY, "source_symbol")}
        row.update(
            selective_call_id=turn["call_id"] if turn else None,
            original_final_call_id=old_turn["call_id"],
            slot_audit=_row_comparison(plan, merged, old_final),
            selective_protocol_errors=merged["protocol_errors"] if merged else None,
            original_partial_envelope_error=old_error,
            original_whole={
                **{
                    k: ref[k]
                    for k in ("status", "score", "features", "expanded_start", "relative_mse_gain_vs_comparator")
                },
                "probe_valid": ref["final_probe_valid"],
                "design_valid": ref["final_real_valid"],
            },
        )
        inputs = {"r": returns[industry], "market": market}
        if symbol in external:
            inputs["ext"] = external[symbol]
        source_error = source_errors.get(catalog[symbol]["url"]) if symbol else None
        selections = {
            "first_valid_only": initially["features"],
            "original_partial": old_final["features"] if old_final else [],
            "selective_strict": merged["strict_features"] if merged else None,
            "selective_partial": merged["features"] if merged else None,
        }
        fitted = {}
        for name, features in selections.items():
            key = json.dumps(features, sort_keys=True)
            if key not in fitted:
                fitted[key] = _evaluate(
                    features,
                    evaluators[industry],
                    inputs,
                    source_error,
                    baselines[industry],
                    supplied[industry],
                    expanded[industry],
                    ref["source_controls"],
                    controls,
                )
            row[name] = fitted[key]
        if (
            ref["status"] == "scored"
            and not source_error
            and (
                row["original_partial"]["status"] != "scored"
                or not math.isclose(
                    row["original_partial"]["score"]["mse"], ref["score"]["mse"], rel_tol=1e-6, abs_tol=1e-9
                )
            )
        ):
            raise ValueError(f"The accepted whole-set response no longer reproduces its archived MSE for {task_id}")
        proposals.append(row)
    report = {
        "experiment": SELECTIVE_EXPERIMENT,
        "requests_sha256": digest,
        "generations_sha256": _sha(output / "generations.json"),
        "reference_requests_sha256": requests["reference_requests_sha256"],
        "reference_generations_sha256": requests["reference_generations_sha256"],
        "reference_scorecard_sha256": _sha(reference / "scorecard.json"),
        "reference_receipts_sha256": _sha(reference / "source_receipts.json"),
        "development_results_previously_observed": True,
        "development_period": "2021–2023, same dates as the original paired experiment",
        "proposals": proposals,
        "overall": _summary(proposals),
        "by_interface": {i: _summary([r for r in proposals if r["interface"] == i]) for i in ("infix", "typed")},
        "baselines": baselines,
        "expanded_start_baselines": expanded,
        "same_source_controls": controls,
        "source_replay_errors": source_errors,
    }
    if source_errors:
        # Keep the original receipts for an unavailable source; the scorecard records which loads failed on replay.
        write_json(output / "source_receipts.json", list(expected_receipts.values()))
    else:
        record_sources(cache, output, digests, verify_existing=True)
    write_json(output / "scorecard.json", report)
    return report
