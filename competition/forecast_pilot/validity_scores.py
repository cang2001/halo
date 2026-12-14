"""Replay the paired formula interfaces and score their frozen proposals on the development forecast dates."""

import hashlib
import json
import re
from itertools import product
from pathlib import Path

import numpy as np

from competition.forecast_pilot.evaluation import ForecastEvaluator
from competition.forecast_pilot.formula_formats import check_proposal, normalize_proposal
from competition.forecast_pilot.pilot import (
    DESIGN_END,
    DEVELOPMENT_END,
    MIN_VALIDATION_CONTRIBUTION,
    PENALTIES,
    data_digest,
    input_digests,
    read_json,
    record_sources,
    replay_with_more_starting_features,
    score_features,
    source_control,
    write_json,
)
from competition.forecast_pilot.sources import formula, load_external, load_returns

INDUSTRIES = ("Chips", "Rtail")
ARMS = ("raw", "web")
INTERFACES = ("infix", "typed")
IDENTITY = ("id", "industry", "arm", "interface", "seed")
EXPERIMENT = "formula_validity_v2"
HEADER = {
    "experiment": EXPERIMENT,
    "model": "Qwen/Qwen3-4B-Instruct-2507",
    "revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
    "image": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
    "device": "cpu",
}


def _assignments(requests, trace, digest):
    if requests.get("experiment") != EXPERIMENT or trace.get("requests_sha256") != digest:
        raise ValueError("The generation trace must belong to this frozen validity experiment")
    if any(trace.get(k) != v for k, v in HEADER.items()):
        raise ValueError("Generation environment differs from the frozen experiment")
    tasks = requests["tasks"]
    cells = {(t["industry"], t["arm"], t["interface"]) for t in tasks}
    expected = set(product(INDUSTRIES, ARMS, INTERFACES))
    if len(tasks) != len(expected) or cells != expected or len({t["id"] for t in tasks}) != len(tasks):
        raise ValueError("Expected one distinct request per industry, source arm and interface")
    block_seeds = {}
    for industry, arm in product(INDUSTRIES, ARMS):
        seeds = [t["seed"] for t in tasks if (t["industry"], t["arm"]) == (industry, arm)]
        if seeds[0] != seeds[1] or type(seeds[0]) is not int:
            raise ValueError("Interface pairs must share a sampling seed")
        block_seeds[industry, arm] = seeds[0]
    if (
        block_seeds["Chips", "raw"] != block_seeds["Rtail", "web"]
        or block_seeds["Chips", "web"] != block_seeds["Rtail", "raw"]
        or block_seeds["Chips", "raw"] == block_seeds["Chips", "web"]
    ):
        raise ValueError("The paired sampling seeds must balance across industries and source arms")
    generated = {row["id"]: row for row in trace["tasks"]}
    requested = {task["id"]: task for task in tasks}
    if len(generated) != len(trace["tasks"]) or generated.keys() - requested.keys():
        raise ValueError("Duplicate or unexpected generation ID")
    for task_id, row in generated.items():
        if any(row.get(k) != requested[task_id][k] for k in IDENTITY):
            raise ValueError(f"Generation metadata differs from request {task_id}")
    if trace.get("status") == "complete" and len(generated) != len(tasks):
        raise ValueError("Completed trace omits assigned tasks")
    return tasks, generated


def _turns(task, row, complete):
    sequence = (["source"] if task["arm"] == "web" else []) + ["features", "repair"]
    turns = row.get("turns", [])
    kinds = [turn["kind"] for turn in turns]
    if kinds != sequence[: len(kinds)] or (complete and kinds != sequence):
        raise ValueError(f"Unexpected turn sequence for {task['id']}")
    for turn in turns:
        kind = turn["kind"]
        source = kind == "source"
        seed = task["seed"] + {"source": 10000, "features": 0, "repair": 1}[kind]
        call_id = f"source/{task['industry']}/{task['seed']}" if source else f"{task['id']}/{kind}"
        settings = {
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 20,
            "do_sample": True,
            "max_new_tokens": 48 if source else 512,
        }
        if turn.get("call_id") != call_id or turn.get("seed") != seed or turn.get("sampling") != settings:
            raise ValueError(f"Sampling settings or call ID differ for {task['id']}/{kind}")
        if not isinstance(turn.get("completion"), str) or not isinstance(turn.get("output_token_ids"), list):
            raise ValueError(f"Missing raw completion or token IDs for {call_id}")
        if (
            turn.get("output_tokens") != len(turn["output_token_ids"])
            or len(turn["output_token_ids"]) > settings["max_new_tokens"]
        ):
            raise ValueError(f"Invalid token count for {call_id}")
        if complete and not source and "validation" not in turn:
            raise ValueError(f"No recorded validation for {call_id}")
    return dict(zip(kinds, turns, strict=True))


def _selected_source(task, row, turns, catalog, shared_sources):
    source = turns.get("source")
    if source is None:
        if any(row.get(k) is not None for k in ("source_symbol", "source_record", "source_call_id")):
            raise ValueError(f"Source receipt without source turn for {task['id']}")
        return None
    if row.get("source_call_id") != source["call_id"]:
        raise ValueError(f"Source lookup call ID differs for {task['id']}")
    block = (task["industry"], task["arm"])
    if source != shared_sources.setdefault(block, source):
        raise ValueError(f"The paired interfaces received different source calls for {block}")
    answer = source["completion"].strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", answer, flags=re.DOTALL | re.IGNORECASE)
    try:
        choice = json.loads(fence.group(1) if fence else answer)
    except ValueError:
        choice = None
    symbol = choice.get("symbol") if isinstance(choice, dict) and set(choice) == {"symbol"} else None
    record = catalog.get(symbol) if isinstance(symbol, str) else None
    if row.get("source_symbol") != (record["symbol"] if record else None) or row.get("source_record") != record:
        raise ValueError(f"Source model decision or catalog record differs for {task['id']}")
    return record


def _messages(task, row, turns, record):
    prompt = task["prompt"]
    if "source" in turns:
        source_messages = turns["source"].get("messages", [])
        if len(source_messages) != 2 or source_messages[1] != {"role": "user", "content": task["source_prompt"]}:
            raise ValueError(f"Source prompt differs from request {task['id']}")
        evidence = record or {"error": row.get("source_error")}
        prompt += "\n\nResult of official series lookup:\n" + json.dumps(evidence, ensure_ascii=False)
    first_messages = [{"role": "system", "content": task["system"]}, {"role": "user", "content": prompt}]
    if "features" in turns and turns["features"].get("messages") != first_messages:
        raise ValueError(f"Feature prompt differs from request {task['id']}")
    if "repair" in turns:
        first = turns["features"]
        validation = first["validation"]
        feedback = (
            'The formula passed the target-free validation probe. Reply exactly {"keep":true}.'
            if validation["valid"]
            else "The formula failed the target-free validation probe. "
            f"Diagnostics: {json.dumps(validation, ensure_ascii=False)}\n"
            "Correct the errors and return the full proposal in the original interface."
        )
        expected = [
            *first_messages,
            {"role": "assistant", "content": first["completion"]},
            {"role": "user", "content": feedback},
        ]
        if turns["repair"].get("messages") != expected:
            raise ValueError(f"Second turn differs from the fixed completion and diagnostic messages for {task['id']}")


def _external_changes(expr, values, inputs):
    """Check observed numeric dependence by rotating available historical source values on design dates only."""
    historical = {key: s.loc[:DESIGN_END] for key, s in inputs.items()}
    source = historical["ext"].copy()
    observed = source.dropna()
    if len(observed) < 2 or observed.nunique() < 2:
        return None
    source.loc[observed.index] = np.roll(observed.to_numpy(), len(observed) // 2)
    historical["ext"] = source
    factual = values.loc["2010":DESIGN_END]
    try:
        changed = formula(expr, historical).reindex(factual.index)
    except (OverflowError, ValueError):
        return None
    observed_scale = float(factual.abs().max())
    return not np.allclose(factual, changed, rtol=1e-9, atol=1e-12 * observed_scale, equal_nan=True)


def _real_check(canonical, inputs, reference, source_error):
    if canonical is None:
        return {"valid": False, "error": "The completion does not decode into permitted features."}, {}, []
    if source_error and any(re.search(r"\bext\b", f["formula"]) for f in canonical):
        return {"valid": None, "error": source_error}, {}, []
    historical = {name: series.loc[:DESIGN_END] for name, series in inputs.items()}
    try:
        additions, audit = score_features(json.dumps({"features": canonical}), historical, reference)
    except (ValueError, TypeError, SyntaxError, OverflowError) as exc:
        return {"valid": False, "error": str(exc)}, {}, []
    for feature in audit:
        feature["changes_when_external_reordered"] = (
            _external_changes(feature["formula"], additions[feature["name"]], historical)
            if feature["uses_external"]
            else False
        )
    return {"valid": True, "error": None}, additions, audit


def _attempt(turn, interface, has_external, inputs, reference, source_error, keep=False):
    if turn is None:
        return None, {}, []
    raw = turn["completion"]
    checked = check_proposal(raw, interface, has_external)
    if keep:
        try:
            answer = json.loads(raw)
        except ValueError:
            answer = None
        keep_valid = isinstance(answer, dict) and set(answer) == {"keep"} and answer["keep"] is True
        recorded = {"kind": "keep", "valid": keep_valid}
    else:
        keep_valid = None
        recorded = checked
    if "validation" in turn and turn["validation"] != recorded:
        raise ValueError(f"Recorded validation differs from independent replay of {turn['call_id']}")
    try:
        canonical = normalize_proposal(raw, interface)
    except ValueError:
        canonical = None
    real, additions, audit = _real_check(canonical, inputs, reference, source_error)
    return (
        {
            "requested": "keep" if keep else "features",
            "call_id": turn["call_id"],
            "probe_valid": checked["valid"],
            "probe_error": checked.get("error"),
            "real_valid": real["valid"],
            "real_error": real["error"],
            "keep_valid": keep_valid,
            "canonical_features": canonical,
        },
        additions,
        audit,
    )


def _frozen_choice(first, second):
    if first and first["probe_valid"]:
        return "first"
    if not second:
        return None
    return "second" if second["probe_valid"] else "baseline"


def _forecast_metrics(row, evaluator, baseline, supplied, expanded, additions, audit, source_controls):
    score = evaluator.evaluate(additions) if row["status"] == "scored" else evaluator.evaluate({})
    row["score"] = score
    row["features"] = audit
    row["low_contribution_count"] = 0
    for f in audit:
        name = f["name"]
        f["active"] = name in score["active"]
        f["development_drop_one_gain"] = score["drop_one_gain"][name]
        f["validation_drop_one_gain"] = score["validation_drop_one_gain"][name]
        f["distinct_from_dictionary_on_design"] = not f["near_dictionary"]
        f["low_contribution"] = (
            bool(f["near_prior_proposal_feature"]) or f["validation_drop_one_gain"] <= MIN_VALIDATION_CONTRIBUTION
        )
        row["low_contribution_count"] += int(f["low_contribution"])
    row["expanded_start"] = (
        replay_with_more_starting_features(evaluator, supplied, expanded, additions)
        if row["status"] == "scored"
        else None
    )
    comparisons = {"dictionary": baseline["dictionary"]["mse"]}
    for count in ("1", "2"):
        compact = baseline["compact_controls"][count]
        comparisons[f"compact_{count}"] = compact["candidates"][compact["selected_index"]]["mse"]
        if count in row["source_controls"]:
            comparisons[f"selected_source_{count}"] = source_controls[row["source_controls"][count]]["mse"]
    row["relative_mse_gain_vs_comparator"] = {key: 1 - score["mse"] / mse for key, mse in comparisons.items()}
    row["matched_feature_count"] = len(additions) if row["status"] == "scored" else None


def _summary(rows):
    observed = [r for r in rows if r["status"] != "missing"]
    return {
        "assigned": len(rows),
        "resolved": len(observed),
        "scored": sum(r["status"] == "scored" for r in rows),
        "invalid": sum(r["status"] == "invalid" for r in rows),
        "missing_infrastructure": len(rows) - len(observed),
        "two_formula_turns_completed": sum(r["second"] is not None for r in rows),
        **{
            key: {"valid": sum(r[key] is True for r in rows), "observed": sum(r[key] is not None for r in rows)}
            for key in ("first_probe_valid", "final_probe_valid", "first_real_valid", "final_real_valid")
        },
        "selected_repair": sum(r["selected"] == "second" for r in rows),
        "initially_invalid_recovered_on_probe": sum(
            r["first_probe_valid"] is False and r["final_probe_valid"] is True for r in rows
        ),
        "initially_invalid_recovered_on_real_data": sum(
            r["first_real_valid"] is False and r["final_real_valid"] is True for r in rows
        ),
        "sets_numerically_using_external": sum(
            any(f["changes_when_external_reordered"] is True for f in r["features"]) for r in rows
        ),
        "active_external_sets": sum(
            any(f["changes_when_external_reordered"] is True and f["active"] for f in r["features"]) for r in rows
        ),
        "mean_gain_resolved": np.mean([r["score"]["gain"] for r in observed]).item() if observed else None,
        "mean_mse_resolved": np.mean([r["score"]["mse"] for r in observed]).item() if observed else None,
        "mean_gain_assigned_with_baseline_fallback": np.mean([r["score"]["gain"] for r in rows]).item(),
        "mean_mse_assigned_with_baseline_fallback": np.mean([r["score"]["mse"] for r in rows]).item(),
    }


def _paired(rows):
    pairs = {}
    for industry, arm in product(INDUSTRIES, ARMS):
        block = {r["interface"]: r for r in rows if (r["industry"], r["arm"]) == (industry, arm)}
        infix, typed = block["infix"], block["typed"]
        valid = [r for r in block.values() if r["status"] == "scored"]
        reward_selections = []
        if len(valid) >= 2 and any(r["low_contribution_count"] for r in valid):
            for weight in PENALTIES:
                choices = [(0.0, "baseline", 0.0)] + [
                    (r["score"]["validation_gain"] - weight * r["low_contribution_count"], r["id"], r["score"]["gain"])
                    for r in (infix, typed)
                    if r["status"] == "scored"
                ]
                reward, pick, gain = max(choices, key=lambda c: c[0])
                reward_selections.append(
                    {
                        "penalty_per_low_contribution_feature": weight,
                        "selected_on_validation": pick,
                        "reward": reward,
                        "development_gain": gain,
                    }
                )
        pairs[f"{industry}/{arm}"] = {
            "seed": infix["seed"],
            "both_resolved": all(r["status"] != "missing" for r in block.values()),
            "infix_id": infix["id"],
            "typed_id": typed["id"],
            "typed_minus_infix_gain_with_baseline_fallback": typed["score"]["gain"] - infix["score"]["gain"],
            "typed_minus_infix_mse_with_baseline_fallback": typed["score"]["mse"] - infix["score"]["mse"],
            "reward_selections": reward_selections,
        }
    return pairs


def score_validity(cache, output):
    """Verify the frozen request and raw turns, then write scorecard.json and source_receipts.json."""
    cache, output = Path(cache), Path(output)
    request_path = output / "requests.json"
    requests = read_json(request_path)
    trace = read_json(output / "generations.json")
    digest = hashlib.sha256(request_path.read_bytes()).hexdigest()
    tasks, generated = _assignments(requests, trace, digest)
    catalog = {record["symbol"]: record for record in requests["catalog"]}
    if len(catalog) != len(requests["catalog"]) or not catalog:
        raise ValueError("The frozen catalog must contain distinct source symbols")
    returns = load_returns(cache).loc[:DEVELOPMENT_END]
    digests = input_digests(returns, requests["catalog"])
    market = returns.mean(axis=1)
    evaluators = {i: ForecastEvaluator(returns, i) for i in INDUSTRIES}
    baselines = {i: ev.baselines() for i, ev in evaluators.items()}
    supplied = {
        i: {k: ev.dictionary[k] for k in ("market_log_rv_5", "downside_log_rv_22")} for i, ev in evaluators.items()
    }
    expanded = {i: ev.evaluate(supplied[i]) for i, ev in evaluators.items()}
    shared_sources, downloaded, source_controls = {}, {}, {}
    proposals = []
    complete = trace.get("status") == "complete"
    for task in tasks:
        raw = generated.get(task["id"], {})
        turns = _turns(task, raw, complete)
        record = _selected_source(task, raw, turns, catalog, shared_sources)
        _messages(task, raw, turns, record)
        industry, interface = task["industry"], task["interface"]
        evaluator = evaluators[industry]
        row = {k: task[k] for k in IDENTITY}
        row.update(source_record=record, source_call_id=raw.get("source_call_id"), source_controls={})
        inputs = {"r": returns[industry], "market": market}
        source_error = None
        if record:
            url = record["url"]
            if url not in downloaded:
                try:
                    ext = load_external(record, cache, returns.index)
                    downloaded[url] = ext, None
                    digests[url] = data_digest(ext.to_frame())
                except (OSError, ValueError) as exc:
                    downloaded[url] = None, str(exc)
            external, source_error = downloaded[url]
            if external is not None:
                inputs["ext"] = external
                for count in (1, 2):
                    key = f"{industry}/{record['symbol']}/{count}"
                    if key not in source_controls:
                        source_controls[key] = source_control(evaluator, external, count)
                    row["source_controls"][str(count)] = key
        row["source_error"] = source_error or raw.get("source_error")
        row["source_lookup_valid"] = record is not None if "source" in turns else None
        row["source_observations_available"] = ("ext" in inputs) if record else None
        first, first_add, first_audit = _attempt(
            turns.get("features"), interface, record is not None, inputs, evaluator.dictionary, source_error
        )
        second, second_add, second_audit = _attempt(
            turns.get("repair"),
            interface,
            record is not None,
            inputs,
            evaluator.dictionary,
            source_error,
            keep=bool(first and first["probe_valid"]),
        )
        selected = _frozen_choice(first, second)
        actual, additions, audit = {
            "first": (first, first_add, first_audit),
            "second": (second, second_add, second_audit),
        }.get(selected, (None, {}, []))
        if second and raw.get("selected") != selected:
            raise ValueError(f"The recorded frozen choice differs for {task['id']}")
        if second:
            completion = raw.get("completion")
            expected = {"features": actual["canonical_features"]} if actual else None
            if (json.loads(completion) if completion is not None else None) != expected:
                raise ValueError(f"Normalized selected completion differs for {task['id']}")
        final_probe = actual["probe_valid"] if actual else (False if selected == "baseline" else None)
        final_real = actual["real_valid"] if actual else (False if selected == "baseline" else None)
        status = "missing" if final_real is None else ("scored" if final_real else "invalid")
        if status == "scored":
            try:
                additions = {f["name"]: formula(f["formula"], inputs) for f in audit}
            except (ValueError, TypeError, SyntaxError, OverflowError) as exc:
                status = "invalid"
                row["development_execution_error"] = str(exc)
        row.update(
            first=first,
            second=second,
            selected=selected,
            status=status,
            first_probe_valid=first["probe_valid"] if first else None,
            final_probe_valid=final_probe,
            first_real_valid=first["real_valid"] if first else None,
            final_real_valid=final_real,
        )
        _forecast_metrics(
            row,
            evaluator,
            baselines[industry],
            supplied[industry],
            expanded[industry],
            additions if status == "scored" else {},
            audit if status == "scored" else [],
            source_controls,
        )
        proposals.append(row)
    report = {
        "requests_sha256": digest,
        "experiment": EXPERIMENT,
        "proposals": proposals,
        "baselines": baselines,
        "expanded_start_baselines": expanded,
        "same_source_controls": source_controls,
        "by_interface": {i: _summary([r for r in proposals if r["interface"] == i]) for i in INTERFACES},
        "by_arm_and_interface": {
            f"{a}/{i}": _summary([r for r in proposals if (r["arm"], r["interface"]) == (a, i)])
            for a, i in product(ARMS, INTERFACES)
        },
        "pairs": _paired(proposals),
    }
    record_sources(cache, output, digests, verify_existing=True)
    write_json(output / "scorecard.json", report)
    return report
