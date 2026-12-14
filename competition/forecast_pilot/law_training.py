"""Score proposed features on extrapolation, build rejection-sampled SFT rows and compare base and tuned Qwen."""

import argparse
import json
import logging
import re
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso
from threadpoolctl import threadpool_limits

from competition.forecast_pilot import domain_generation as domain
from competition.forecast_pilot import law_tasks
from competition.forecast_pilot.ceiling import GRIDS, classical_predictions
from competition.forecast_pilot.domain_evaluation import RATIOS
from competition.forecast_pilot.domain_formulas import compile_feature
from competition.forecast_pilot.masking_study import call_frontier
from competition.forecast_pilot.pilot import read_json, write_json

logger = logging.getLogger(__name__)

EXPERIMENT = "law_training_quick_v1"
TRAIN_COUNT = 300
TRAIN_SEED = 20261210
EVAL_COUNT = 60
EVAL_SEED = 20261211
QWEN_SAMPLES = 8
FRONTIER_SAMPLES = 2
KEEP_PER_TASK = 2
GAIN_THRESHOLD = 0.9  # a kept set must cut out-of-range MSE by at least 10% against the plain Lasso
SFT_TEST_SHARE = 0.1
ALPHAS = np.logspace(-4, 0, 13)
DRAWS = 10_000
SEED = 20261212
# The GRPO reward's clip on the error ratio, so one exact law or one blow-up does not set a group's scale.
RATIO_FLOOR, RATIO_CEILING = 1e-3, 10.0
# The credit reward: a proposed feature counts as contributing when dropping it raises the set's log error ratio by
# more than CREDIT_THRESHOLD; each feature that does not, or does not compile, costs USELESS_PENALTY.
CREDIT_THRESHOLD = 0.01
USELESS_PENALTY = 0.5
# Every Qwen reply in these runs proposed three features; an unread reply is charged for three useless ones.
EXPECTED_FEATURES = 3
GRPO_REWARDS = ("gain", "credit")
# Object fields a reply may hold its formula under, in the order the reader tries them.
FORMULA_FIELDS = ("formula", "feature", "expression")


def _unwrapped(text: str) -> str:
    """Rewrite an array of objects as an array of formulas.

    Each object gives its first string field among FORMULA_FIELDS, else its only field; base 8B often wrote the formula
    under ``feature`` beside a ``description``, which an earlier reader dropped.
    """
    try:
        items = json.loads(text)
    except (ValueError, RecursionError):
        return text
    if not isinstance(items, list) or not items or not all(isinstance(i, dict) for i in items):
        return text
    for field in FORMULA_FIELDS:
        if all(isinstance(i.get(field), str) for i in items):
            return json.dumps([i[field] for i in items])
    if all(len(i) == 1 for i in items):
        return json.dumps([next(iter(i.values())) for i in items])
    return text


def extract_formulas(text: str) -> list[str]:
    """Return the formula strings of a reply, reading the first JSON array even inside a code fence.

    An array of objects reads as their ``formula`` fields, or their only fields. Base and tuned replies go through
    the same reader, so a tuned model cannot win on formatting alone.
    """
    parsed = domain.parse_slots(_unwrapped(text.strip()))
    if parsed["array_valid"]:
        return parsed["strings"]
    match = re.search(r"\[[^\[\]]*\]", text, flags=re.DOTALL)
    return domain.parse_slots(_unwrapped(match.group(0)))["strings"] if match else []


def _design(frame, formulas, train):
    """Build raw-plus-formula columns, impute missing values with training medians and drop dead columns."""
    columns, valid = [frame[c].to_numpy(dtype=float) for c in frame.columns], []
    for formula in formulas:
        try:
            values = compile_feature(formula, frame)
        except (ValueError, SyntaxError, KeyError, TypeError, RecursionError):
            continue
        observed = values[train][np.isfinite(values[train])]
        if len(observed) < 0.8 * train.sum() or np.ptp(observed) == 0:
            continue
        columns.append(np.where(np.isfinite(values), values, np.median(observed)))
        valid.append(formula)
    return np.column_stack(columns), valid


def _standardize(x, rows):
    mean, scale = x[rows].mean(axis=0), x[rows].std(axis=0)
    scale[scale == 0] = 1.0
    return (x - mean) / scale


def _lasso_mse(x, y, split):
    """Choose alpha on validation with a fit on training rows, refit on both and return the test MSE."""
    train, valid, test = (split == "train"), (split == "valid"), (split == "test")
    y_scale = y[train].std() or 1.0

    def fit(rows, alpha):
        z = _standardize(x, rows)
        model = Lasso(alpha=alpha, max_iter=20_000, tol=1e-6).fit(z[rows], y[rows] / y_scale)
        return model.predict(z) * y_scale

    errors = [np.mean((fit(train, a)[valid] - y[valid]) ** 2) for a in ALPHAS]
    best = ALPHAS[int(np.nanargmin(errors))]
    prediction = fit(train | valid, best)
    return float(np.mean((prediction[test] - y[test]) ** 2))


def _ols_mse(x, y, split):
    """Fit ordinary least squares on standardized columns over training and validation rows; return the test MSE.

    Nothing is tuned, so validation rows only add data; a useless column keeps its fitted weight, unlike the Lasso.
    """
    fit_rows, test = split != "test", split == "test"
    z = np.column_stack([np.ones(len(y)), _standardize(x, fit_rows)])
    coef, *_ = np.linalg.lstsq(z[fit_rows], y[fit_rows], rcond=None)
    return float(np.mean((z[test] @ coef - y[test]) ** 2))


REGRESSORS = {"lasso": _lasso_mse, "ols": _ols_mse}


def score_set(data, formulas: list[str], regressor: str = "lasso") -> dict:
    """Score a feature set on the range split's test rows against the same regressor on the raw inputs alone."""
    fit_mse = REGRESSORS[regressor]
    split = np.asarray(data.split)
    y = data.target.to_numpy(dtype=float)
    train = split == "train"
    with threadpool_limits(limits=1), np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        plain = fit_mse(_design(data.features, [], train)[0], y, split)
        x, valid = _design(data.features, formulas, train)
        mse = fit_mse(x, y, split) if valid else plain
    ratio = mse / plain if plain > 0 else 1.0
    if not np.isfinite(ratio):
        ratio = float("inf")
    return {"mse": mse, "plain_mse": plain, "ratio": ratio, "valid": valid, "proposed": len(formulas)}


def strong_baseline_mse(data) -> dict:
    """Choose the best strong classical model on validation, refit it on training and validation, score test.

    Candidates are the ceiling study's grids on the raw inputs; a fit that cannot run on a task is skipped.
    """
    split = np.asarray(data.split)
    order = np.concatenate([np.flatnonzero(split == s) for s in ("train", "valid", "test")])
    x = data.features.to_numpy(dtype=float)[order]
    y = data.target.to_numpy(dtype=float)[order]
    n_train, n_dev = int((split == "train").sum()), int((split != "test").sum())
    best = None
    with threadpool_limits(limits=1), np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for kind, grid in GRIDS.items():
            for params in grid:
                try:
                    prediction, _ = classical_predictions(kind, params, x[:n_dev], y[:n_dev], n_train, RATIOS, SEED)
                except (ValueError, MemoryError) as exc:
                    logger.warning("skipping %s %s: %s", kind, params, exc)
                    continue
                columns = prediction.reshape(len(prediction), -1)
                for j in range(columns.shape[1]):
                    error = float(np.mean((columns[:, j] - y[n_train:n_dev]) ** 2))
                    if np.isfinite(error) and (best is None or error < best[0]):
                        best = (error, kind, params, j)
        _, kind, params, j = best
        prediction, _ = classical_predictions(kind, params, x, y, n_dev, RATIOS, SEED)
    test = prediction.reshape(len(prediction), -1)[:, j]
    return {"mse": float(np.mean((test - y[n_dev:]) ** 2)), "kind": kind, "params": params, "column": j}


def prepare(directory: Path) -> dict:
    """Freeze the task lists and the sampling requests; refuse any training card that names an eval input."""
    train = law_tasks.build_tasks(law_tasks.training_families(), TRAIN_COUNT, TRAIN_SEED)
    held_out = law_tasks.build_tasks(law_tasks.HELD_OUT_FAMILIES, EVAL_COUNT, EVAL_SEED)
    for task in train:
        violations = law_tasks.card_violations(task["card"])
        if violations:
            raise ValueError(f"Training card {task['id']} contains evaluation terms {violations}")
    requests = {
        "experiment": EXPERIMENT,
        "samples": QWEN_SAMPLES,
        "train": [{"id": t["id"], "messages": law_tasks.messages(t["card"])} for t in train],
        "eval": [{"id": t["id"], "messages": law_tasks.messages(t["card"])} for t in held_out],
        "real": [{"id": f"real/{n}", "messages": law_tasks.messages(c)} for n, c in law_tasks.real_cards().items()],
    }
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "requests.json", requests)
    return requests


def eval_tasks(suite_cache: Path, domain_cache: Path) -> list[dict]:
    """Return the held-out synthetic tasks and the four real tasks, regenerated from their frozen seeds."""
    held_out = law_tasks.build_tasks(law_tasks.HELD_OUT_FAMILIES, EVAL_COUNT, EVAL_SEED)
    return held_out + law_tasks.real_tasks(suite_cache, domain_cache)


def frontier(directory: Path, workers: int = 6) -> dict:
    """Ask Claude for two feature sets per training task and save the raw trace; it is never regenerated."""
    output = directory / "frontier-trace.json"
    if output.exists():
        raise FileExistsError("A frontier trace already exists")
    requests = read_json(directory / "requests.json")
    jobs = [(t, k) for t in requests["train"] for k in range(FRONTIER_SAMPLES)]
    with ThreadPoolExecutor(workers) as pool:
        replies = list(pool.map(lambda job: call_frontier(job[0]["messages"]), jobs))
    rows = [{"id": t["id"], "sample": k, **reply} for (t, k), reply in zip(jobs, replies, strict=True)]
    trace = {
        "experiment": EXPERIMENT,
        "rows": rows,
        "cost_usd": sum(r.get("total_cost_usd") or 0 for r in rows),
    }
    write_json(output, trace)
    return trace


def _candidates(directory: Path) -> dict[str, list[dict]]:
    """Gather Qwen and Claude replies per training task as parsed formula sets with their source."""
    out: dict[str, list[dict]] = {}
    for row in read_json(directory / "qwen-train.json")["rows"]:
        out.setdefault(row["id"], []).append({"source": "qwen", "formulas": extract_formulas(row["completion"])})
    for row in read_json(directory / "frontier-trace.json")["rows"]:
        if row.get("result") and not row.get("is_error"):
            out.setdefault(row["id"], []).append({"source": "claude", "formulas": extract_formulas(row["result"])})
    return out


def select_targets(task: dict, candidates: list[dict]) -> list[dict]:
    """Keep up to two distinct, fully valid sets that pass the gain threshold, best first."""
    scored, seen = [], set()
    for candidate in candidates:
        formulas = candidate["formulas"]
        if not formulas or tuple(formulas) in seen:
            continue
        seen.add(tuple(formulas))
        result = score_set(task["data"], formulas)
        if len(result["valid"]) == len(formulas) and result["ratio"] <= GAIN_THRESHOLD:
            scored.append({**candidate, "ratio": result["ratio"]})
    scored.sort(key=lambda c: (c["ratio"], sum(map(len, c["formulas"]))))
    return scored[:KEEP_PER_TASK]


def build_sft(
    directory: Path, exclude: tuple[str, ...] = (), name: str = "sft", sources: tuple[str, ...] = ("qwen", "claude")
) -> dict:
    """Write the SFT train and test JSONL files from the targets kept per training task.

    ``exclude`` drops the rows of whole families and ``sources`` limits the candidates, for ablations; the
    held-out test tasks stay the same.
    """
    train = law_tasks.build_tasks(law_tasks.training_families(), TRAIN_COUNT, TRAIN_SEED)
    candidates = _candidates(directory)
    rng = np.random.default_rng(SEED)
    held = set(rng.choice(len(train), int(SFT_TEST_SHARE * len(train)), replace=False).tolist())
    splits, kept_log = {"train": [], "test": []}, []
    for i, task in enumerate(train):
        pool = [c for c in candidates.get(task["id"], []) if c["source"] in sources]
        targets = [] if task["family"] in exclude else select_targets(task, pool)
        kept_log.append({"id": task["id"], "kept": targets, "candidates": len(candidates.get(task["id"], []))})
        for target in targets:
            reply = json.dumps(target["formulas"], ensure_ascii=False)
            row = {"messages": [*law_tasks.messages(task["card"]), {"role": "assistant", "content": reply}]}
            splits["test" if i in held else "train"].append(row)
    sft = directory / name
    sft.mkdir(parents=True, exist_ok=True)
    for split_name, rows in splits.items():
        (sft / f"{split_name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    summary = {
        "tasks": len(train),
        "tasks_with_target": sum(bool(k["kept"]) for k in kept_log),
        "rows": {k: len(v) for k, v in splits.items()},
        "sources": {s: sum(t["source"] == s for k in kept_log for t in k["kept"]) for s in ("qwen", "claude")},
    }
    summary["excluded_families"] = list(exclude)
    summary["candidate_sources"] = list(sources)
    write_json(directory / f"{name}-summary.json", {**summary, "tasks_detail": kept_log})
    return summary


def build_format_control(directory: Path, name: str = "sft-format-control", matched: str = "sft") -> dict:
    """Write SFT rows that teach the format only: random parsed base replies, as many per task as ``sft`` kept.

    The rows keep the tuned rows' tasks, counts and held-out split, but no reply is chosen for its score.
    """
    train = law_tasks.build_tasks(law_tasks.training_families(), TRAIN_COUNT, TRAIN_SEED)
    kept = {d["id"]: len(d["kept"]) for d in read_json(directory / f"{matched}-summary.json")["tasks_detail"]}
    replies: dict[str, list[list[str]]] = {}
    for row in read_json(directory / "qwen-train.json")["rows"]:
        formulas = extract_formulas(row["completion"])
        if formulas and formulas not in replies.setdefault(row["id"], []):
            replies[row["id"]].append(formulas)
    rng = np.random.default_rng(SEED)
    held = set(rng.choice(len(train), int(SFT_TEST_SHARE * len(train)), replace=False).tolist())
    picker = np.random.default_rng(SEED + 1)
    splits, short = {"train": [], "test": []}, 0
    for i, task in enumerate(train):
        pool = replies.get(task["id"], [])
        count = min(kept.get(task["id"], 0), len(pool))
        short += kept.get(task["id"], 0) - count
        for j in picker.choice(len(pool), count, replace=False) if count else []:
            reply = json.dumps(pool[int(j)], ensure_ascii=False)
            row = {"messages": [*law_tasks.messages(task["card"]), {"role": "assistant", "content": reply}]}
            splits["test" if i in held else "train"].append(row)
    sft = directory / name
    sft.mkdir(parents=True, exist_ok=True)
    for split_name, rows in splits.items():
        (sft / f"{split_name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    summary = {"rows": {k: len(v) for k, v in splits.items()}, "rows_short_of_sft": short}
    write_json(directory / f"{name}-summary.json", summary)
    return summary


def grpo_reward(ratio: float) -> float:
    """Return minus the log of a set's error ratio, clipped to [1e-3, 10]: a cut in out-of-range error scores above 0.

    An unread reply is scored as ratio 1, no gain; the advantages are rank-based, so only the order matters.
    """
    return -float(np.log(np.clip(ratio, RATIO_FLOOR, RATIO_CEILING)))


def feature_credit(data, formulas: list[str], regressor: str = "lasso") -> dict:
    """Score a set and each valid feature's leave-one-out contribution to its out-of-range error.

    A contribution is the rise in the log error ratio when that feature alone is dropped from the valid set; the
    Lasso zeroes a useless feature at no cost, so the set's own score cannot tell it from a useful one.
    """
    full = score_set(data, formulas, regressor)
    log_full = np.log(np.clip(full["ratio"], RATIO_FLOOR, RATIO_CEILING))
    contributions = {}
    for formula in full["valid"]:
        rest = [f for f in full["valid"] if f != formula]
        log_rest = np.log(np.clip(score_set(data, rest, regressor)["ratio"], RATIO_FLOOR, RATIO_CEILING))
        contributions[formula] = float(log_rest - log_full)
    return {"ratio": full["ratio"], "proposed": len(formulas), "contributions": contributions}


def credit_reward(credit: dict) -> float:
    """Return the gain reward less USELESS_PENALTY for each proposed feature that contributes nothing or fails."""
    useful = sum(c > CREDIT_THRESHOLD for c in credit["contributions"].values())
    return grpo_reward(credit["ratio"]) - USELESS_PENALTY * (credit["proposed"] - useful)


def _reply_reward(data, text: str, reward: str, regressor: str) -> float:
    """Score one reply under the named GRPO reward, with ``regressor`` fitting the sets."""
    formulas = extract_formulas(text)
    if reward == "gain":
        return grpo_reward(score_set(data, formulas, regressor)["ratio"] if formulas else 1.0)
    if not formulas:
        return grpo_reward(1.0) - USELESS_PENALTY * EXPECTED_FEATURES
    return credit_reward(feature_credit(data, formulas, regressor))


def build_grpo(directory: Path, name: str = "grpo", reward: str = "gain", regressor: str = "lasso") -> dict:
    """Write offline-GRPO rows: each training task's own Qwen replies as one group, scored by ``reward``.

    ``gain`` is minus the log error ratio; ``credit`` also charges each feature that adds nothing out of range.
    ``regressor`` fits the sets: least squares keeps a weight on every column, so its gain already charges padding.
    The held-out SFT test tasks become the test split, so the GRPO and SFT runs see the same training tasks.
    """
    if reward not in GRPO_REWARDS:
        raise ValueError(f"reward must be one of {GRPO_REWARDS}, got {reward!r}")
    train = law_tasks.build_tasks(law_tasks.training_families(), TRAIN_COUNT, TRAIN_SEED)
    replies: dict[str, list[str]] = {}
    for row in read_json(directory / "qwen-train.json")["rows"]:
        replies.setdefault(row["id"], []).append(row["completion"])
    rng = np.random.default_rng(SEED)
    held = set(rng.choice(len(train), int(SFT_TEST_SHARE * len(train)), replace=False).tolist())
    splits: dict[str, list[dict]] = {"train": [], "test": []}
    rewards_all = []
    for i, task in enumerate(train):
        completions, rewards = [], []
        for text in replies.get(task["id"], []):
            completions.append([{"role": "assistant", "content": text}])
            rewards.append(_reply_reward(task["data"], text, reward, regressor))
        if len(completions) < 2:
            continue
        rewards_all.extend(rewards)
        row = {"prompt": law_tasks.messages(task["card"]), "completions": completions, "rewards": rewards}
        splits["test" if i in held else "train"].append(row)
    out = directory / name
    out.mkdir(parents=True, exist_ok=True)
    for split_name, rows in splits.items():
        (out / f"{split_name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    summary = {
        "reward": reward,
        "regressor": regressor,
        "groups": {k: len(v) for k, v in splits.items()},
        "completions": len(rewards_all),
        "mean_reward": float(np.mean(rewards_all)),
        "tied_groups": sum(len(set(r["rewards"])) == 1 for v in splits.values() for r in v),
    }
    write_json(directory / f"{name}-summary.json", summary)
    return summary


def _task_scores(task: dict, completions: list[str], baseline_mse: float | None, regressor: str = "lasso") -> dict:
    """Score each reply; against the plain Lasso by default, or against ``baseline_mse`` when given."""
    sets = [extract_formulas(c) for c in completions]
    results = [score_set(task["data"], s, regressor) for s in sets]
    if baseline_mse is not None:
        results = [{**r, "ratio": r["mse"] / baseline_mse if baseline_mse > 0 else 1.0} for r in results]
    logs = [float(np.log(min(max(r["ratio"], 1e-6), 1e6))) for r in results]
    return {
        "mean_log_ratio": float(np.mean(logs)),
        "pass_rate": float(np.mean([r["ratio"] <= GAIN_THRESHOLD for r in results])),
        "valid_rate": float(np.mean([bool(r["valid"]) for r in results])),
        "sets": [{"formulas": s, "ratio": r["ratio"]} for s, r in zip(sets, results, strict=True)],
    }


def _bootstrap(differences: np.ndarray) -> dict:
    rng = np.random.default_rng(SEED)
    means = differences[rng.integers(0, len(differences), (DRAWS, len(differences)))].mean(axis=1)
    return {
        "mean": float(differences.mean()),
        "lower": float(np.quantile(means, 0.025)),
        "upper": float(np.quantile(means, 0.975)),
    }


def evaluate(
    tasks: list[dict],
    generations: dict[str, dict],
    baselines: dict[str, float] | None = None,
    regressor: str = "lasso",
) -> dict:
    """Score every model's samples per task and compare each model with the first, by task-level bootstrap.

    ``baselines`` maps task ids to a test MSE that replaces the plain Lasso as the reference.
    """
    labels = list(generations)
    baselines = baselines or {}
    by_model = {}
    for label, trace in generations.items():
        replies: dict[str, list[str]] = {}
        for row in trace["rows"]:
            replies.setdefault(row["id"], []).append(row["completion"])
        by_model[label] = {
            t["id"]: _task_scores(t, replies.get(t["id"], []), baselines.get(t["id"]), regressor) for t in tasks
        }
    groups = {"held_out_synthetic": [t["id"] for t in tasks if t["family"] != "real"]}
    groups["real"] = [t["id"] for t in tasks if t["family"] == "real"]
    summary = {}
    for group, ids in groups.items():
        summary[group] = {}
        for label in labels:
            rows = [by_model[label][i] for i in ids]
            summary[group][label] = {k: float(np.mean([r[k] for r in rows])) for k in ("mean_log_ratio", "pass_rate")}
        for label in labels[1:]:
            for metric in ("mean_log_ratio", "pass_rate"):
                diff = np.array([by_model[label][i][metric] - by_model[labels[0]][i][metric] for i in ids])
                summary[group][f"{label}_minus_{labels[0]}_{metric}"] = _bootstrap(diff)
    return {"experiment": EXPERIMENT, "summary": summary, "tasks": by_model}


def pooled_difference(scorecard: dict, labels: list[str], reference: str) -> dict:
    """Compare the per-task mean over ``labels`` (one model per training seed) with ``reference``, by task bootstrap.

    Each task's score is averaged over the seeds before the bootstrap, so the interval reflects task variation of
    the seed-averaged model; the per-seed comparisons stay in the scorecard.
    """
    tasks = scorecard["tasks"]
    out = {}
    for group, real in (("held_out_synthetic", False), ("real", True)):
        ids = [i for i in tasks[reference] if i.startswith("real/") == real]
        for metric in ("mean_log_ratio", "pass_rate"):
            pooled = np.array([np.mean([tasks[label][i][metric] for label in labels]) for i in ids])
            out.setdefault(group, {})[metric] = _bootstrap(
                pooled - np.array([tasks[reference][i][metric] for i in ids])
            )
    return {"labels": labels, "reference": reference, "pooled_minus_reference": out}


def main():
    """Run one stage: prepare, frontier, sft, format-control, grpo or evaluate."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "frontier", "sft", "format-control", "grpo", "evaluate", "pool"))
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--suite-cache", type=Path)
    parser.add_argument("--domain-cache", type=Path)
    parser.add_argument("--models", nargs="*", default=["base", "tuned"], help="generation files eval-<label>.json")
    parser.add_argument("--exclude", nargs="*", default=[], help="families to drop from the SFT rows")
    parser.add_argument("--name", help="output folder; each stage defaults to its own (sft, sft-format-control, grpo)")
    parser.add_argument("--sources", nargs="*", default=["qwen", "claude"], help="candidate sources for SFT rows")
    parser.add_argument("--matched", default="sft", help="SFT set whose per-task counts the format control copies")
    parser.add_argument("--reward", choices=GRPO_REWARDS, default="gain", help="GRPO reward")
    parser.add_argument("--baseline", choices=("plain", "strong"), default="plain")
    parser.add_argument("--regressor", choices=tuple(REGRESSORS), default="lasso", help="model that scores a set")
    parser.add_argument("--output", default="scorecard.json")
    parser.add_argument("--scorecard", default="scorecard.json", help="scorecard the pool stage reads")
    args = parser.parse_args()
    named = {"name": args.name} if args.name else {}
    if args.stage == "prepare":
        requests = prepare(args.directory)
        logger.info("%d train and %d eval requests", len(requests["train"]), len(requests["eval"]))
    elif args.stage == "frontier":
        logger.info("frontier cost $%.2f", frontier(args.directory)["cost_usd"])
    elif args.stage == "format-control":
        logger.info("%s", build_format_control(args.directory, matched=args.matched, **named))
    elif args.stage == "grpo":
        logger.info("%s", build_grpo(args.directory, reward=args.reward, regressor=args.regressor, **named))
    elif args.stage == "pool":
        scorecard = read_json(args.directory / args.scorecard)
        result = pooled_difference(scorecard, args.models[1:], args.models[0])
        write_json(args.directory / args.output, result)
        logger.info("%s", json.dumps(result, indent=2))
    elif args.stage == "sft":
        logger.info("%s", build_sft(args.directory, tuple(args.exclude), sources=tuple(args.sources), **named))
    else:
        tasks = eval_tasks(args.suite_cache, args.domain_cache)
        generations = {m: read_json(args.directory / f"eval-{m}.json") for m in args.models}
        baselines = None
        if args.baseline == "strong":
            strong = {t["id"]: strong_baseline_mse(t["data"]) for t in tasks}
            write_json(args.directory / "strong-baselines.json", strong)
            baselines = {k: v["mse"] for k, v in strong.items()}
        result = {**evaluate(tasks, generations, baselines, args.regressor), "baseline": args.baseline}
        result["regressor"] = args.regressor
        write_json(args.directory / args.output, result)
        logger.info("%s", json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
