"""Build the eight repair requests from the frozen first drafts of the paired formula experiment."""

import hashlib
import json
from pathlib import Path

from competition.forecast_pilot.selective_repair import repair_plan

REFERENCE_DIR = Path(__file__).resolve().parent / "results" / "validity"
REFERENCE_REQUESTS_SHA256 = "f09dbab10466e9b14d9fabc70bd43b3b45ab95f89281f53d32bcaf7f0ad3f95c"
REFERENCE_GENERATIONS_SHA256 = "71d57ca88f6a48a3f0a1a02b60b6567e78b462c20f27d50ad846e234a0144c79"
SELECTIVE_EXPERIMENT = "selective_formula_repair_v3"


def _read_reference(path, expected_digest):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_digest:
        raise ValueError(f"{path.name} differs from the frozen bfloat16 reference experiment")
    return json.loads(payload)


def build_selective_requests(reference: Path = REFERENCE_DIR) -> dict:
    requests = _read_reference(reference / "requests.json", REFERENCE_REQUESTS_SHA256)
    trace = _read_reference(reference / "generations.json", REFERENCE_GENERATIONS_SHA256)
    tasks = []
    for row in trace["tasks"]:
        initial = next(turn for turn in row["turns"] if turn["kind"] == "features")
        plan = repair_plan(initial["completion"], row["interface"], row["source_symbol"] is not None)
        if all(slot["first_valid"] for slot in plan["slots"]):
            raise ValueError(f"{row['id']} has no invalid formula to repair")
        task = {k: row[k] for k in ("id", "industry", "arm", "interface", "seed", "source_symbol")}
        task.update(
            initial_messages=initial["messages"],
            initial_completion=initial["completion"],
            repair_feedback=plan["feedback"],
        )
        tasks.append(task)
    return {
        "experiment": SELECTIVE_EXPERIMENT,
        "reference_requests_sha256": REFERENCE_REQUESTS_SHA256,
        "reference_generations_sha256": REFERENCE_GENERATIONS_SHA256,
        "catalog": requests["catalog"],
        "tasks": tasks,
    }
