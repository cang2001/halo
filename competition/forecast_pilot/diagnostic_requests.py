"""Freeze matched formula-generation prompts and model revisions for the size and grammar comparison."""

import argparse
import json
from pathlib import Path

from competition.forecast_pilot.evaluation import ForecastEvaluator
from competition.forecast_pilot.pilot import DEVELOPMENT_END, data_digest, input_digests, record_sources, write_json
from competition.forecast_pilot.sources import load_catalog, load_external, load_returns

EXPERIMENT = "capacity_format_v1"
MODELS = (
    ("april4b", "Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"),
    ("april8b", "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
    ("july4b", "Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"),
)
SPECIFICATIONS = (
    (
        "relative_magnitude",
        False,
        "For each session subtract the market return from the industry return, then take the absolute value. "
        "Return the five-session trailing mean of those magnitudes.",
        "mean(abs(r-market),5)",
    ),
    (
        "past_dispersion",
        False,
        "Compute the population standard deviation of the market-minus-industry spread over ten trading sessions. "
        "Use the ten-session window ending two sessions before today.",
        "lag(std(market-r,10),2)",
    ),
    (
        "external_change",
        True,
        "Take the log magnitude of the VIX level available today and subtract the log magnitude of the VIX level "
        "that was available five sessions earlier. Preserve the newer-minus-older direction.",
        "logabs(ext)-logabs(lag(ext,5))",
    ),
    (
        "standardized_spread",
        False,
        "Start with today's five-session industry-return z-score. Subtract the market-return z-score calculated "
        "two sessions ago using the 22-session window ending on that earlier date.",
        "zscore(r,5)-lag(zscore(market,22),2)",
    ),
)
SYSTEM = (
    "Write exactly one compact JSON expression for the requested financial time series. An input is a quoted "
    "series name. An operation is a JSON array starting with its quoted operator. The unary operators abs and "
    "logabs take one expression. logabs(x) is log(abs(x)+1e-12). The binary operators add, sub, mul and div "
    "take two expressions in left-to-right order. The time-series operators lag, mean, std and zscore take one "
    "expression followed by an unquoted integer window from 2, 5, 10 or 22. Rolling windows end today. Both "
    "std and zscore use population standard deviation. Compose up to three operators along any root-to-input path. Use only the "
    "listed input series. Reply with the expression alone, without prose or code fences."
)


def _messages(instruction, external):
    inputs = (
        'The input "r" is the daily industry return and "market" is the daily equal-weight industry market return. '
    )
    if external:
        inputs += 'The additional input "ext" is the latest Cboe VIX close dated strictly before the forecast day. '
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": inputs + instruction}]


def build_requests(contexts, vix):
    tasks = [
        {
            "id": name,
            "kind": "translation",
            "has_external": external,
            "messages": _messages(words, external),
            "reference_formula": reference,
        }
        for name, external, words, reference in SPECIFICATIONS
    ]
    for industry, title in (("Food", "food products"), ("Trans", "transportation")):
        for external in (False, True):
            instruction = (
                f"Invent one feature for a Lasso that predicts next-five-session log realized variance in the {title} "
                "industry at today's close. The fitted columns and error summaries below describe the existing "
                "model. Their names are context only. Compose a feature that could correct a forecast error. "
            )
            if external:
                instruction += "Incorporate the available VIX series into the feature. "
            tasks.append(
                {
                    "id": f"{industry.lower()}-{'vix' if external else 'raw'}",
                    "kind": "forecast",
                    "industry": industry,
                    "has_external": external,
                    "messages": _messages(instruction + json.dumps(contexts[industry], sort_keys=True), external),
                }
            )
    models = [{"label": label, "hub_id": hub_id, "revision": revision} for label, hub_id, revision in MODELS]
    order = [
        {"model": model["label"], "task_id": task["id"], "mode": mode}
        for m, model in enumerate(models)
        for i, task in enumerate(tasks)
        for mode in (("free", "hard") if (i + m) % 2 == 0 else ("hard", "free"))
    ]
    return {
        "experiment": EXPERIMENT,
        "models": models,
        "tasks": tasks,
        "order": order,
        "max_new_tokens": 80,
        "catalog_entry": vix,
    }


def prepare(cache, output):
    panel = load_returns(cache).loc[:DEVELOPMENT_END]
    catalog = load_catalog(cache)
    (vix,) = [s for s in catalog if s["symbol"] == "VIX"]
    contexts = {industry: ForecastEvaluator(panel, industry).context() for industry in ("Food", "Trans")}
    write_json(output / "requests.json", build_requests(contexts, vix))
    digests = input_digests(panel, catalog)
    digests[vix["url"]] = data_digest(load_external(vix, cache, panel.index).to_frame())
    record_sources(cache, output, digests, verify_existing=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.cache, args.output)


if __name__ == "__main__":
    main()
