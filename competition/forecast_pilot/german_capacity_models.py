"""Freeze the German price prompts across Gemma, Muse Glimmer and Qwen checkpoints."""

import argparse
import hashlib
import json
from pathlib import Path

from competition.forecast_pilot.diagnostic_requests import MODELS as DIAGNOSTIC_MODELS

EXPERIMENT = "german_capacity_v1"
FROZEN_SHA = "876243da9f24e3aef461c539d1a6846a00a9c08065b9332ff5dc470d0c6d4083"
PROMPTS_AND_DECODING_SHA = "abe3cb476dbc22ba664e3f75072bc16bdd891d17fad93dbba8ef83ee4701acc5"
MODEL_SPECS = (
    ("gemma26b", "google/gemma-4-26B-A4B-it", "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"),
    ("muse30b", "meta-models/Muse-Glimmer-30B", "1297fd7dfeac4598948a5d15886968435c81c2b7"),
    next(s for s in DIAGNOSTIC_MODELS if s[0] == "july4b"),
    ("gemmae4b", "google/gemma-4-E4B-it", "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"),
    ("july30b", "Qwen/Qwen3-30B-A3B-Instruct-2507", "0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe"),
)
COMPARISONS = (
    ("july4b", "gemma26b"),
    ("july4b", "muse30b"),
    ("gemmae4b", "gemma26b"),
    ("july4b", "july30b"),
)
SOURCE = Path(__file__).parent / "results/german-prices/prompt-check/requests.json"


def native_generation(label):
    """Return the template arguments and any final-answer header needed before the grammar starts."""
    if label == "muse30b":
        return {"reasoning_strength": "low"}, " to=user<|message|>"
    if any(label == spec[0] for spec in MODEL_SPECS):
        return {"enable_thinking": False}, ""
    raise ValueError(f"Unknown checkpoint label {label!r}.")


def _assignments(tasks):
    models = [{"label": label, "hub_id": hub, "revision": revision} for label, hub, revision in MODEL_SPECS]
    order = [{"model": m["label"], "task_id": t["id"], "mode": "hard"} for m in models for t in tasks]
    return {"experiment": EXPERIMENT, "models": models, "order": order}


def capacity_requests(raw):
    """Build the complete checkpoint queue from the archived six-request experiment."""
    if hashlib.sha256(raw).hexdigest() != FROZEN_SHA:
        raise ValueError("The source must be the frozen six-prompt German comparison.")
    data = json.loads(raw)
    return {**data, **_assignments(data["tasks"])}


def validate_capacity(payload):
    """Verify the messages, source cards, decoding settings, revisions and full assignment order."""
    unchanged = {k: v for k, v in payload.items() if k not in {"experiment", "models", "order"}}
    canonical = json.dumps(unchanged, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if hashlib.sha256(canonical.encode()).hexdigest() != PROMPTS_AND_DECODING_SHA:
        raise ValueError("The German prompts and decoding settings must match the archived six requests.")
    if any(payload.get(k) != v for k, v in _assignments(payload["tasks"]).items()):
        raise ValueError("The checkpoint identities and ordered assignments must match the frozen comparison.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    payload = capacity_requests(SOURCE.read_bytes())
    validate_capacity(payload)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
