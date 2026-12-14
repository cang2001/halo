"""Count non-contributing features per held-out reply for each model (a mechanism check, not preregistered).

Usage: PYTHONPATH=. python3 useless_check.py <run dir> <ceiling data dir> <label> [<label> ...]
"""

import json
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from competition.forecast_pilot import law_training as tr

logger = logging.getLogger(__name__)

RUN, DATA = map(Path, sys.argv[1:3])
TASKS = {t["id"]: t for t in tr.eval_tasks(DATA / "suite", DATA / "domain") if t["family"] != "real"}


def useless(job: tuple[str, str]) -> int:
    """Return how many of a reply's features fail to compile or add nothing out of range."""
    task_id, text = job
    formulas = tr.extract_formulas(text)
    if not formulas:
        return tr.EXPECTED_FEATURES
    credit = tr.feature_credit(TASKS[task_id]["data"], formulas)
    return credit["proposed"] - sum(v > tr.CREDIT_THRESHOLD for v in credit["contributions"].values())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for label in sys.argv[3:]:
        with (RUN / f"eval-{label}.json").open() as handle:
            jobs = [(r["id"], r["completion"]) for r in json.load(handle)["rows"] if r["id"] in TASKS]
        with ProcessPoolExecutor(8) as pool:
            counts = np.array(list(pool.map(useless, jobs, chunksize=16)))
        logger.info(
            "%-10s mean useless features per reply %.2f; replies with all three useful %.1f%%",
            label,
            counts.mean(),
            100 * np.mean(counts == 0),
        )
