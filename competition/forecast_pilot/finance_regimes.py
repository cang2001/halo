"""Test LLM volatility features where forecasts must extrapolate: turbulent months, and the unseen 2024–26 period.

``regime`` ranks calendar months by mean prior-close VIX, trains on the calmest 60%, validates on the next 20%
and tests on the most turbulent 20%, purging rows whose 22-session labels would overlap another partition.
``forward`` trains through 2020, validates on 2021–23 and tests from 2024, which no earlier study scored.
Each industry selects among classical and LLM candidates on validation, as the classical-ceiling study did.
"""

import argparse
import hashlib
import json
import logging
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from competition.forecast_pilot.belgian_lasso import _digest
from competition.forecast_pilot.ceiling import GRIDS, classical_predictions, lasso_path_fit
from competition.forecast_pilot.ceiling_study import search_sets
from competition.forecast_pilot.diagnostic_grammar import parse_expression
from competition.forecast_pilot.domain_evaluation import RATIOS, _Columns
from competition.forecast_pilot.domain_formulas import compile_feature
from competition.forecast_pilot.edit_evaluation import _first_min
from competition.forecast_pilot.evaluation import BASE_FEATURES, HOLDOUT, _dictionary, _log_rv
from competition.forecast_pilot.headroom import _trace_rows
from competition.forecast_pilot.masking_study import FRONTIER_MODEL, call_frontier
from competition.forecast_pilot.pilot import read_json, write_json
from competition.forecast_pilot.sources import FRENCH_URL, _snapshot, formula, load_external, load_returns
from competition.forecast_pilot.suite_evaluation import _cluster_intervals, _gates

logger = logging.getLogger(__name__)
SCHEMA = "finance_regimes_v1"
FRONTIER_EXPERIMENT = "finance_frontier_features_v1"
DESIGNED = Path(__file__).resolve().parent / "results" / "designed-features"
INDUSTRIES = ("Aero", "Chems", "Insur", "Mach", "Steel", "Util")
HORIZON = 22
# VIX starts in January 1990; the dictionary's longest window needs 126 earlier sessions.
FIT_START = pd.Timestamp("1990-07-02")
VALID_START = pd.Timestamp("2021-01-01")
SPLITS = ("regime", "forward")
REGIME_SHARES = (0.6, 0.8)
VIX_URL = "https://cdn-api.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
SOURCE_SHA256 = {
    FRENCH_URL: "b9d36d571e968d71f7b03207e7fed6398554f953719b8c1bf3ee3ad8d00e7520",
    VIX_URL: "768a06929407201bd6e943863f641ff3572bce7ef07453bd6728ef6bc95cb0c6",
}
PROPOSERS = ("codex", "qwen", "frontier")
FRONTIER_SAMPLES = (1, 2)
NONLINEAR = ("forest", "boost", "mlp", "kernel")
CLASSICAL = {
    "har": list(BASE_FEATURES),
    "har_vix": [*BASE_FEATURES, "log_vix"],
    "har_vix_market": [*BASE_FEATURES, "log_vix", "market"],
}
# Formula arms extend the plain baseline, or the baseline with the inputs every proposer could see.
BASES = {"raw": "har", "full": "har_vix_market"}
SEARCH_FIELDS = (*BASE_FEATURES, "vix", "market", "r")
SEED = 20261209
DRAWS = 10_000
FAMILY = len(SPLITS) * len(PROPOSERS)
PRIMARY = tuple((f"{p}_policy", "strong_champion") for p in PROPOSERS)
SECONDARY = (
    ("strong_champion", "classical_champion"),
    ("search_plan", "strong_champion"),
    *((f"{p}_plan", other) for p in PROPOSERS for other in ("strong_champion", "search_plan", "har_vix")),
)
REPORTED = ("classical_champion", "strong_champion", "har_vix", "search_plan") + tuple(
    f"{p}_{kind}" for p in PROPOSERS for kind in ("plan", "policy")
)


@dataclass(frozen=True)
class IndustryData:
    """Every candidate input column, formula input and target for one industry on the trading index."""

    columns: pd.DataFrame
    inputs: dict[str, pd.Series]
    target: pd.Series
    eligible: pd.Series


def load_sources(cache: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load the pinned French industry returns and VIX closes; raises if either snapshot changed."""
    for url, digest in SOURCE_SHA256.items():
        if hashlib.sha256(_snapshot(url, cache)).hexdigest() != digest:
            raise ValueError(f"The cached snapshot of {url} differs from the pinned SHA-256; restore the pinned file")
    panel = load_returns(cache)
    return panel, load_external({"symbol": "VIX", "url": VIX_URL}, cache, panel.index)


def industry_data(panel: pd.DataFrame, vix: pd.Series, industry: str) -> IndustryData:
    """Build the dictionary, VIX and market columns, the 22-session log-variance target and eligible origins."""
    r = panel[industry].astype(float)
    market = panel.mean(axis=1)
    columns = _dictionary(panel, industry)
    columns["log_vix"] = np.log(vix)
    columns["market"] = market
    columns["vix"] = vix
    columns["r"] = r
    target = _log_rv(r**2, HORIZON).shift(-HORIZON)
    eligible = target.notna() & columns[list(BASE_FEATURES)].notna().all(axis=1) & vix.notna()
    eligible &= columns.index >= FIT_START
    return IndustryData(columns, {"r": r, "market": market, "ext": vix}, target, eligible)


def assign_split(index: pd.DatetimeIndex, eligible: pd.Series, vix: pd.Series, kind: str) -> np.ndarray:
    """Label each origin train, valid, test or empty for one split; rows near another partition are emptied.

    A row is dropped when any origin within ``HORIZON`` sessions belongs to a different partition, so no
    training or validation label shares a session with a test label.
    """
    label_end = index.to_series().shift(-HORIZON)
    usable = eligible.to_numpy() & (label_end < HOLDOUT).to_numpy()
    split = np.full(len(index), "", dtype=object)
    if kind == "forward":
        split[usable & (label_end < VALID_START).to_numpy()] = "train"
        split[usable & (index >= VALID_START)] = "valid"
        split[eligible.to_numpy() & (index >= HOLDOUT)] = "test"
    elif kind == "regime":
        months = index.to_period("M")
        month_vix = vix[usable].groupby(months[usable]).mean().sort_values(kind="stable")
        cuts = [math.ceil(share * len(month_vix)) for share in REGIME_SHARES]
        labels = pd.Series("test", index=month_vix.index, dtype=object)
        labels.iloc[: cuts[1]] = "valid"
        labels.iloc[: cuts[0]] = "train"
        split[usable] = labels.reindex(months[usable]).to_numpy()
    else:
        raise ValueError(f"Unknown split {kind!r}; expected one of {SPLITS}")
    codes = pd.Series(split).map({"train": 0, "valid": 1, "test": 2}).fillna(-1).to_numpy(dtype=int)
    conflict = np.zeros(len(index), dtype=bool)
    for shift in range(1, HORIZON + 1):
        a, b = codes[:-shift], codes[shift:]
        clash = (a >= 0) & (b >= 0) & (a != b)
        conflict[:-shift] |= clash
        conflict[shift:] |= clash
    split[conflict] = ""
    if not {"train", "valid", "test"} <= set(split):
        raise ValueError(f"The {kind} split leaves an empty partition")
    return split.astype(str)


def _formula_values(arm: str, text: str, data: IndustryData) -> pd.Series:
    """Evaluate a formula on the trading index: search formulas row by row, LLM formulas as time series."""
    if arm == "search":
        frame = data.columns[list(SEARCH_FIELDS)]
        return pd.Series(compile_feature(text, frame), index=frame.index)
    return formula(text, data.inputs).reindex(data.columns.index)


def _formula_columns(arm: str, formulas: list[str], data: IndustryData) -> tuple[dict[str, pd.Series], list[str]]:
    """Evaluate a set's formulas; one that fails to evaluate is left out, as a malformed reply was before."""
    columns, rejected = {}, []
    for text in formulas:
        try:
            columns[f"{arm}/{text}"] = _formula_values(arm, text, data)
        except ValueError:
            rejected.append(text)
    return columns, rejected


def _development_rows(split: np.ndarray) -> tuple[np.ndarray, int]:
    """Return training then validation positions and the training count, the layout every fit uses."""
    train = np.flatnonzero(split == "train")
    return np.concatenate([train, np.flatnonzero(split == "valid")]), len(train)


def _pretest_digest(data: IndustryData, rows: np.ndarray) -> str:
    """Hash every column and target value a selection may read."""
    frame = data.columns.iloc[rows].assign(target=data.target.iloc[rows])
    return hashlib.sha256(frame.to_csv(float_format="%.12g").encode()).hexdigest()


def _lasso(data: IndustryData, names: list[str], extra: dict[str, pd.Series], rows, n: int, ratios):
    """Fit a Lasso path on the first ``n`` of ``rows`` and return predictions on the rest and coefficients."""
    frame = data.columns[names].join(pd.DataFrame(extra, index=data.columns.index))
    matrix = frame.to_numpy(dtype=float)[rows]
    return lasso_path_fit(matrix, data.target.to_numpy()[rows], n, ratios)


def _active(extra: dict, names: list[str], coefficients: np.ndarray) -> list[str]:
    """Return the formulas whose standardized coefficient is nonzero."""
    return [key for key, b in zip([*names, *extra], coefficients, strict=True) if key in extra and b != 0]


def select_industry(data: IndustryData, split: np.ndarray, bank: dict[str, list[list[str]]]) -> dict:
    """Fit every candidate on training rows, score validation and choose each method; reads no test row."""
    rows, n = _development_rows(split)
    train, valid = rows[:n], rows[n:]
    y_valid = data.target.to_numpy()[valid]
    candidates = {}

    def lasso(cid, names, extra, details):
        pred, coef = _lasso(data, names, extra, rows, n, RATIOS)
        mse = np.square(pred - y_valid[:, None]).mean(axis=0)
        i = _first_min(mse)
        candidates[cid] = {
            "kind": "lasso",
            **details,
            "alpha_ratio": RATIOS[i],
            "validation_mse": float(mse[i]),
            "validation_active_formulas": _active(extra, names, coef[:, i]),
        }

    for name, names in CLASSICAL.items():
        lasso(name, names, {}, {"columns": name})
    dictionary = [*data.columns.columns.difference(["vix", "r"], sort=False)]
    lasso("dictionary", dictionary, {}, {"columns": "dictionary"})
    matrix = data.columns[dictionary].to_numpy(dtype=float)[rows]
    y_rows = data.target.to_numpy()[rows]
    strong = []
    for kind in NONLINEAR:
        for i, params in enumerate(GRIDS[kind]):
            cid = f"{kind}_{i}"
            pred, converged = classical_predictions(kind, params, matrix, y_rows, n, RATIOS, SEED)
            mse = float(np.square(pred - y_valid).mean())
            candidates[cid] = {"kind": kind, "params": params, "validation_mse": mse, "converged": converged}
            strong.append(cid)

    search_frame = data.columns[list(SEARCH_FIELDS)].iloc[rows]
    cols = _Columns(search_frame, n, "finance")
    arms = {**bank, "search": search_sets(cols, search_frame, data.target.to_numpy()[train])}
    ids = {}
    for arm, sets in arms.items():
        ids[arm] = []
        for set_id, formulas in enumerate(sets, start=1):
            extra, rejected = _formula_columns(arm, formulas, data)
            for basis, base in BASES.items():
                cid = f"{arm}_{set_id}_{basis}"
                details = {"arm": arm, "set": set_id, "basis": basis, "formulas": formulas, "rejected": rejected}
                lasso(cid, CLASSICAL[base], extra, details)
                ids[arm].append(cid)

    def choose(options):
        return options[_first_min([candidates[k]["validation_mse"] for k in options])]

    classical = [*CLASSICAL, "dictionary"]
    methods = {"classical_champion": choose(classical), "har_vix": "har_vix"}
    methods["strong_champion"] = choose([*classical, *strong, *ids["search"]])
    methods["search_plan"] = choose(ids["search"])
    for proposer in PROPOSERS:
        methods[f"{proposer}_plan"] = choose(ids[proposer])
        methods[f"{proposer}_policy"] = choose([methods["strong_champion"], *ids[proposer]])
    return {
        "n_train": len(train),
        "n_valid": len(valid),
        "train_dates": [str(data.columns.index[train[0]].date()), str(data.columns.index[train[-1]].date())],
        "pretest_sha256": _pretest_digest(data, rows),
        "search_sets": arms["search"],
        "candidates": candidates,
        "methods": methods,
    }


def _predict(cid: str, lock: dict, data: IndustryData, split: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Refit one locked candidate on training and validation rows and predict the test rows."""
    development = _development_rows(split)[0]
    rows, n = np.concatenate([development, np.flatnonzero(split == "test")]), len(development)
    c = lock["candidates"][cid]
    if c["kind"] == "lasso":
        if "arm" in c:
            extra, _ = _formula_columns(c["arm"], c["formulas"], data)
            names = CLASSICAL[BASES[c["basis"]]]
        else:
            extra = {}
            names = (
                CLASSICAL[c["columns"]]
                if c["columns"] in CLASSICAL
                else [*data.columns.columns.difference(["vix", "r"], sort=False)]
            )
        pred, coef = _lasso(data, names, extra, rows, n, [c["alpha_ratio"]])
        return pred[:, 0], _active(extra, names, coef[:, 0])
    dictionary = [*data.columns.columns.difference(["vix", "r"], sort=False)]
    matrix = data.columns[dictionary].to_numpy(dtype=float)[rows]
    pred, _ = classical_predictions(c["kind"], c["params"], matrix, data.target.to_numpy()[rows], n, RATIOS, SEED)
    return pred, []


def frontier(output: Path) -> dict:
    """Ask the frontier model twice per industry with the exact messages the frozen Qwen run received."""
    if output.exists():
        raise FileExistsError("A frontier trace already exists; it is never regenerated in place")
    requests = read_json(DESIGNED / "requests.json")
    rows = []
    for sample in FRONTIER_SAMPLES:
        for task in requests["tasks"]:
            reply = call_frontier(task["messages"])
            rows.append({"industry": task["industry"], "sample": sample, "messages": task["messages"], **reply})
            logger.info("frontier %s sample=%s exit=%s", task["industry"], sample, reply["exit_code"])
    trace = {"model": FRONTIER_MODEL, "experiment": FRONTIER_EXPERIMENT, "rows": rows}
    write_json(output, trace)
    return trace


def _parsed(raw: str | None) -> list[str]:
    """Return a one-formula set, or an empty set for a reply outside the grammar, as for Qwen."""
    try:
        return [parse_expression((raw or "").strip(), True)]
    except ValueError:
        return []


def proposal_banks(frontier_trace: Path) -> dict[str, dict[str, list[list[str]]]]:
    """Collect each industry's frozen Codex set, frozen Qwen set and the two frontier sets."""
    protocol = read_json(DESIGNED / "protocol.json")
    if tuple(protocol["industries"]) != INDUSTRIES:
        raise ValueError("The industries differ from the designed-features protocol")
    codex = [parse_expression(json.dumps(spec["expression"]), True) for spec in protocol["proposals"].values()]
    qwen = _trace_rows(DESIGNED / "requests.json", read_json(DESIGNED / "generations.json"), list(INDUSTRIES))
    trace = read_json(frontier_trace)
    if trace["model"] != FRONTIER_MODEL or trace["experiment"] != FRONTIER_EXPERIMENT:
        raise ValueError("The frontier trace comes from a different model or experiment")
    banks = {}
    for industry in INDUSTRIES:
        replies = sorted((r for r in trace["rows"] if r["industry"] == industry), key=lambda r: r["sample"])
        if [r["sample"] for r in replies] != list(FRONTIER_SAMPLES):
            raise ValueError(f"Expected one frontier reply per sample for {industry}")
        row = qwen.get(industry)
        banks[industry] = {
            "codex": [codex],
            "qwen": [_parsed(row["completion"] if row else None)],
            "frontier": [_parsed(r.get("result")) for r in replies],
        }
    return banks


def _select_job(job):
    """Run one (split, industry) selection in a worker process."""
    cache, split_kind, industry, bank = job
    with threadpool_limits(limits=1):
        panel, vix = load_sources(cache)
        data = industry_data(panel, vix, industry)
        split = assign_split(data.columns.index, data.eligible, vix, split_kind)
        return split_kind, industry, select_industry(data, split, bank)


def validate(cache: Path, frontier_trace: Path, output: Path, workers: int) -> dict:
    """Select every candidate and method on validation for both splits and write the hashed lock."""
    banks = proposal_banks(frontier_trace)
    jobs = [(cache, s, i, banks[i]) for s in SPLITS for i in INDUSTRIES]
    locks = {s: {} for s in SPLITS}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split_kind, industry, lock in pool.map(_select_job, jobs):
            locks[split_kind][industry] = lock
            logger.info("selected %s %s", split_kind, industry)
    record = {
        "schema": SCHEMA,
        "frontier_sha256": hashlib.sha256(frontier_trace.read_bytes()).hexdigest(),
        "banks": banks,
        "splits": {s: {i: locks[s][i] for i in INDUSTRIES} for s in SPLITS},
    }
    receipt = {"sha256": _digest(record), "payload": record}
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "selection.json", receipt)
    return receipt


def _test_job(job):
    """Refit one (split, industry)'s locked methods and return its test predictions."""
    cache, split_kind, industry, lock = job
    with threadpool_limits(limits=1):
        panel, vix = load_sources(cache)
        data = industry_data(panel, vix, industry)
        split = assign_split(data.columns.index, data.eligible, vix, split_kind)
        if _pretest_digest(data, _development_rows(split)[0]) != lock["pretest_sha256"]:
            raise ValueError(f"{split_kind}/{industry} training or validation rows changed after selection")
        test = np.flatnonzero(split == "test")
        dates = data.columns.index[test]
        table = pd.DataFrame({"industry": industry, "date": dates, "target": data.target.to_numpy()[test]})
        active = {}
        for cid in dict.fromkeys(lock["methods"].values()):
            table[cid], active[cid] = _predict(cid, lock, data, split)
        return split_kind, industry, table, active


def score_test(cache: Path, selection: Path, output: Path, workers: int) -> dict:
    """Refit the locked methods, score the test rows and compare them with whole-month paired intervals."""
    receipt = read_json(selection)
    if _digest(receipt["payload"]) != receipt["sha256"]:
        raise ValueError("The selection lock was edited after it was written")
    splits = receipt["payload"]["splits"]
    jobs = [(cache, s, i, splits[s][i]) for s in SPLITS for i in INDUSTRIES]
    tables, actives = {s: {} for s in SPLITS}, {s: {} for s in SPLITS}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split_kind, industry, table, active in pool.map(_test_job, jobs):
            tables[split_kind][industry], actives[split_kind][industry] = table, active
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    for split_kind in SPLITS:
        losses, archive = [], []
        per_industry = {}
        for industry in INDUSTRIES:
            table, methods = tables[split_kind][industry], splits[split_kind][industry]["methods"]
            by_alias = pd.DataFrame({alias: (table[cid] - table.target) ** 2 for alias, cid in methods.items()})
            losses.append(by_alias)
            archive.append(table.rename(columns={cid: f"pred/{cid}" for cid in methods.values()}))
            per_industry[industry] = {
                alias: {"candidate": methods[alias], "mse": float(by_alias[alias].mean())} for alias in REPORTED
            }
        stacked = pd.concat(losses, ignore_index=True)
        rows = pd.concat(archive, ignore_index=True)
        groups = rows.date.dt.to_period("M").astype(str).to_numpy()
        pairs = [*PRIMARY, *SECONDARY]
        intervals = _cluster_intervals(stacked, groups, pairs, draws=DRAWS, seed=SEED, family=FAMILY)
        comparisons = {f"{a}_vs_{b}": intervals[(a, b)] for a, b in pairs}
        gates = {}
        for proposer in PROPOSERS:
            kept = [
                industry
                for industry in INDUSTRIES
                if actives[split_kind][industry][splits[split_kind][industry]["methods"][f"{proposer}_policy"]]
            ]
            gates[proposer] = {
                **_gates(comparisons[f"{proposer}_policy_vs_strong_champion"], bool(kept)),
                "industries_with_active_formula": kept,
            }
        rows.to_csv(output / f"{split_kind}-predictions.csv.gz", index=False, float_format="%.10g")
        results[split_kind] = {
            "n_rows": len(rows),
            "n_months": int(len(set(groups))),
            "test_dates": [str(rows.date.min().date()), str(rows.date.max().date())],
            "pooled_mse": {alias: float(stacked[alias].mean()) for alias in REPORTED},
            "by_industry": per_industry,
            "comparisons": comparisons,
            "gates": gates,
        }
    record = {"schema": SCHEMA, "selection_sha256": receipt["sha256"], "family_size": FAMILY, "splits": results}
    write_json(output / "scorecard.json", record)
    return record


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    front = commands.add_parser("frontier")
    front.add_argument("--output", type=Path, required=True)
    for name in ("validate", "test"):
        command = commands.add_parser(name)
        command.add_argument("--cache", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--workers", type=int, default=6)
        command.add_argument("--frontier" if name == "validate" else "--selection", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "frontier":
        frontier(args.output)
    elif args.command == "validate":
        validate(args.cache, args.frontier, args.output, args.workers)
    else:
        score_test(args.cache, args.selection, args.output, args.workers)


if __name__ == "__main__":
    main()
