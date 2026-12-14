"""Prepare the 2016 prompts or replay the frozen German day-ahead price pilot."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from competition.forecast_pilot import german_evaluation as ev
from competition.forecast_pilot.diagnostic_requests import MODELS
from competition.forecast_pilot.diagnostic_scores import _message_digest
from competition.forecast_pilot.german_outages import OUTAGE_CARD, OUTAGE_PROVENANCE, load_outage_feature
from competition.forecast_pilot.sources import _snapshot, _write_atomic

PIN = "47d6e0629f65ebd19d3c12cb5689dbad0c2ea078"
ZENODO = "https://zenodo.org/records/4624805/files/"
FILES = {
    "DE.csv": (
        f"https://raw.githubusercontent.com/jeslago/epftoolbox/{PIN}/forecasts/Forecasts_DE_DNN_LEAR_ensembles.csv",
        "1577f8ae0851fb536e654b69608c94840a9813aa5776d04691dd5ec1a2a3ea13",
    ),
    "inputs_DE.csv": (ZENODO + "DE.csv", "e421cf4eb160cecfec6c7c8222e7168b3c751d0dd6771ba21401784f3f2a4565"),
    "inputs_NP.csv": (ZENODO + "NP.csv", "a077763129e9b01dc0f9d27ef4376db4c6bbbe3e16d3bb7df47a10b20d0fdee7"),
}
EXPERIMENT = "german_day_ahead_v1"
LABEL, HUB_ID, REVISION = next(m for m in MODELS if m[0] == "july4b")
DIMENSIONS = (
    ("scarcity", "Look for a condition under which the expected supply-demand balance changes the price response."),
    ("ramps", "Look for a change in the hourly profile that a regression on separate levels tends to miss."),
    ("regime", "Look for a regime in which a similar forecast input has a different implication for price."),
)
GRAMMAR = (
    "Return one compact JSON expression. A leaf is a quoted input name. A unary array starts with abs or logabs "
    "(log of absolute value plus 1e-12), followed by its argument. A binary array starts with add, sub, mul or "
    "div followed by its two arguments in order. A window array starts with lag, mean, std or zscore, followed "
    "by its argument and an integer from 2,5,10,22. Windows end at this delivery-hour slot and std uses the "
    "population definition. Nest at most three operators along a path. Reply with the expression alone."
)
TASK = (
    "Predict each of tomorrow's 24 German day-ahead auction prices, EUR/MWh, at noon Europe/Berlin today. "
    "The target for the correction is realized price minus the published LEAR ensemble forecast. "
    "The inputs r (Amprion regional load forecast in MW) and market (total wind and solar forecast in MW "
    "across Amprion, TenneT and 50Hertz) cover different areas. Tomorrow's forecast profiles are known together. "
    "The sparse correction can already fit levels, lags, hourly changes, the load-renewables product, "
    "their squared difference and ratio, and the level and asinh of an external input when available. "
    "A simple correction can abstain. Invent one feature that may explain a remaining error under a two-slope cap."
)
NORDIC_CARD = (
    "ext is yesterday's corresponding local-hour day-ahead price in the Nord Pool benchmark, EUR/MWh. "
    "Yesterday's prices cleared two calendar days before delivery D. The publisher normalizes DST to 24 slots. "
    "Source: https://zenodo.org/records/4624805 ."
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(path, (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode())


def benchmark_files(cache):
    if cache.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Place the public dataset cache outside the checkout")
    cache.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, (url, expected) in FILES.items():
        path = cache / name
        if not path.exists():
            raw = _snapshot(url, cache)
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError(f"Downloaded data differs from the frozen digest for {name}")
            _write_atomic(path, raw)
        if digest(path) != expected:
            raise ValueError(f"Cached data differs from the frozen digest for {name}")
        paths[name] = path
    return paths


def previous_nordic_price(path, slots):
    frame = pd.read_csv(path, index_col=0, parse_dates=True, skipinitialspace=True)
    if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError("Nordic delivery slots must be increasing and unique")
    prior = frame.Price.reindex(slots - pd.Timedelta(days=1))
    if not np.isfinite(prior.to_numpy()).all():
        raise ValueError("Missing prior-day Nordic price for a German delivery slot")
    return prior.set_axis(slots).rename("nord_pool")


def messages(system, user):
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def make_requests(diagnostics, outage_card):
    descriptions = {"outages": outage_card, "nord_pool": NORDIC_CARD, "none": "Use only the two operator forecasts."}
    cards = []
    for key, description in descriptions.items():
        d = diagnostics[key]
        evidence = {
            "2016_validation_MSE": d["validation_mse"],
            "active_predictors": d["calibration_nonzero"],
            "mean_error_by_six_hour_band": d["mean_validation_error_by_hour_band"],
            "input_summaries": d["inputs_in_validation"],
        }
        cards.append(
            {
                "id": key,
                "has_external": key != "none",
                "card": description + " Earlier model diagnostics: " + json.dumps(evidence, separators=(",", ":")),
            }
        )
    tasks = [
        {
            "id": "lookup",
            "kind": "search_query",
            "messages": messages(
                "Write only one short public dataset search query for DataCite. Use ordinary English keywords.",
                "Find a historical external time series that could explain German day-ahead power price forecast errors "
                "in 2016 and 2017 and was available before the prior-day noon auction.",
            ),
        },
        {
            "id": "select",
            "kind": "source_choice",
            "search_task_id": "lookup",
            "choices": cards,
            "messages": messages(
                "Choose one eligible source ID, written as a JSON string.",
                "Which external input, if any, would best improve a sparse price correction beyond German regional load "
                "and wind/solar forecasts? Consider forecast timing and the 2016 residuals in the source cards.",
            ),
        },
    ]
    for arm in ("fixed", "choice"):
        for dim, instruction in DIMENSIONS:
            task = {
                "id": f"{arm}_{dim}",
                "kind": "forecast",
                "has_external": True,
                "messages": messages(GRAMMAR, TASK + " " + instruction),
            }
            if arm == "fixed":
                task["messages"][1]["content"] += (
                    "\nAvailable external input and model diagnostics\n" + cards[0]["card"]
                )
            else:
                task["source_choice_id"] = "select"
            tasks.append(task)
    mode = {"search_query": "search", "source_choice": "source_choice", "forecast": "hard"}
    for task in tasks:
        task["messages_sha256"] = _message_digest(task["messages"])
    return {
        "experiment": EXPERIMENT,
        "models": [{"label": LABEL, "hub_id": HUB_ID, "revision": REVISION}],
        "seed": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        "sampling": {"do_sample": False, "num_beams": 1, "repetition_penalty": 1.0, "max_new_tokens": 80},
        "tasks": tasks,
        "order": [{"model": LABEL, "task_id": t["id"], "mode": mode[t["kind"]]} for t in tasks],
    }


def load_data(cache, end):
    paths = benchmark_files(cache)
    panel = ev.load_german_panel(paths["DE.csv"], paths["inputs_DE.csv"], end=end)
    sources = {
        "outages": load_outage_feature(cache, panel.index),
        "nord_pool": previous_nordic_price(paths["inputs_NP.csv"], panel.index),
        "none": None,
    }
    return panel, sources


def prepare(cache, output):
    panel, sources = load_data(cache, ev.DESIGN_END)
    diagnostics = {name: ev.training_diagnostics(panel, series) for name, series in sources.items()}
    write_json(output / "design-diagnostics.json", diagnostics)
    outage_card = OUTAGE_CARD + " " + OUTAGE_PROVENANCE["units"] + ". Source: " + OUTAGE_PROVENANCE["doi"]
    write_json(output / "requests.json", make_requests(diagnostics, outage_card))
    write_json(
        output / "sources.json",
        {
            "benchmark": {n: {"url": u, "sha256": h} for n, (u, h) in FILES.items()},
            "outages": OUTAGE_PROVENANCE,
            "nord_pool": NORDIC_CARD,
            "benchmark_method": "https://arxiv.org/abs/2008.08004",
            "nordic_auction": "https://www.nordpoolgroup.com/en/the-power-market/Day-ahead-market/",
        },
    )


def load_receipt(records):
    requests_path = records / "requests.json"
    requests = json.loads(requests_path.read_bytes())
    trace_path = records / "generations.json"
    trace = json.loads(trace_path.read_bytes())
    if (
        trace["requests_sha256"] != digest(requests_path)
        or trace["models"] != requests["models"]
        or trace["experiment"] != EXPERIMENT
        or trace["order"] != requests["order"]
        or [x["task_id"] for x in trace["rows"]] != [x["task_id"] for x in requests["order"]]
        or trace["status"] != "complete"
    ):
        raise ValueError("The generation receipt must match every frozen task and the pinned model")
    rows = {r["task_id"]: r for r in trace["rows"]}
    for task, order in zip(requests["tasks"], requests["order"], strict=True):
        row = rows[task["id"]]
        if (
            row["original_messages_sha256"] != task["messages_sha256"]
            or row["messages_sha256"] != _message_digest(row["messages"])
            or task["messages_sha256"] != _message_digest(task["messages"])
            or row["model"] != LABEL
            or row["revision"] != REVISION
            or row["hub_id"] != HUB_ID
            or row["mode"] != order["mode"]
            or row["seed"] != requests["seed"]
            or len(row["input_ids"]) != row["input_tokens"]
            or len(row["output_ids"]) != row["output_tokens"]
            or not 0 < row["output_tokens"] <= row["max_new_tokens"]
            or row["ended_eos"] != (row["output_ids"][-1] in row["eos_token_ids"])
        ):
            raise ValueError(f"Frozen request, checkpoint or token receipt mismatch at {task['id']}")
    return requests, rows


def score(cache, records, output):
    requests, rows = load_receipt(records)
    chosen = rows["select"].get("selected_source")
    if chosen not in requests["tasks"][1]["choices"]:
        raise ValueError("Missing or unregistered external choice")
    panel, sources = load_data(cache, ev.FOLDS[-1][1])
    output.mkdir(parents=True, exist_ok=True)
    scorecard = {
        "requests_sha256": digest(records / "requests.json"),
        "generations_sha256": digest(records / "generations.json"),
        "selected_source": chosen["id"],
        "arms": {},
    }
    for arm, source in (("fixed", "outages"), ("choice", chosen["id"])):
        proposals = {}
        for dim, _ in DIMENSIONS:
            ticket = f"{arm}_{dim}"
            row = rows[ticket]
            if row["has_external"] != (source != "none") or (arm == "choice" and row["selected_source"] != chosen):
                raise ValueError(f"Source mismatch at {ticket}")
            proposals[ticket] = row["completion"]
        scorecard["arms"][arm] = ev.evaluate_german(
            panel, proposals, dict.fromkeys(proposals, sources[source]), daily_path=output / f"{arm}-daily.csv.gz"
        )
    write_json(output / "scorecard.json", scorecard)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=["prepare", "score"])
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--records", type=Path, default=Path(__file__).parent / "results/german-prices")
    args = parser.parse_args()
    if args.operation == "prepare":
        prepare(args.cache, args.output)
    else:
        score(args.cache, args.records, args.output)
