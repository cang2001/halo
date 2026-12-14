"""Second law-training pilot: more stories, a greedy baseline's error summary in the prompt, per-formula targets.

A reply is scored against greedy + Lasso (raw inputs plus up to three forward-selected generic features), and a
training target keeps only the formulas that each cut greedy's out-of-range error, so it may be the empty array.
"""

import argparse
import json
import logging
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from competition.forecast_pilot import law_tasks
from competition.forecast_pilot import law_training as v1
from competition.forecast_pilot import suite_generation as suite
from competition.forecast_pilot.domain_evaluation import _Columns
from competition.forecast_pilot.law_stories import EXTRA_STORIES
from competition.forecast_pilot.masking_study import call_frontier
from competition.forecast_pilot.pilot import read_json, write_json

logger = logging.getLogger(__name__)

EXPERIMENT = "law_training_v2"
STORIES = law_tasks.STORIES + EXTRA_STORIES
TRAIN_COUNT = 600
TRAIN_SEED = 20261213
QWEN_SAMPLES = 8
FRONTIER_SAMPLES = 1
GAIN_THRESHOLD = 0.9  # each kept formula must cut the current out-of-range MSE by at least 10%
# ...and remove at least this share of greedy's own MSE, so noise after a near-exact law is not kept.
MIN_ABSOLUTE_GAIN = 0.01
MAX_FEATURES = 3
FOLDS = 5
SEED = 20261214
WORKERS = 8
FRESH_COUNT = 300
FRESH_SEED = 20261215
GENERIC_NAMES = {
    "square": "sq({0})",
    "signed_log1p": "log(1+{0})",
    "signed_sqrt": "sqrt({0})",
    "hinge25": "pos({0}-q25)",
    "hinge50": "pos({0}-q50)",
    "hinge75": "pos({0}-q75)",
    "product": "{0}*{1}",
    "ratio": "{0}/{1}",
}
INSTRUCTION = (
    "Use only the exact input identifiers shown. The baseline is refit on the training rows with your features added "
    "and scored on rows beyond the training range. Suggest up to three new features that fix errors the baseline "
    "still makes there; return [] if none would help. " + suite.INSTRUCTION.split("generic feature library. ", 1)[1]
)


def build_tasks(families: tuple[str, ...], count: int, seed: int) -> list[dict]:
    """Draw ``count`` tasks cycling through this pilot's stories of ``families``, with per-task seeds from ``seed``."""
    stories = [s for s in STORIES if s.family in families]
    if not stories:
        raise ValueError(f"No stories for families {families}")
    seeds = np.random.default_rng(seed).integers(0, 2**31, count)
    return [law_tasks.build_task(stories[i % len(stories)], int(s)) for i, s in enumerate(seeds)]


def training_families() -> tuple[str, ...]:
    """Return every family of this pilot's stories that is not held out."""
    return tuple(dict.fromkeys(s.family for s in STORIES if s.family not in law_tasks.HELD_OUT_FAMILIES))


def _valid_mse(x, y, split) -> tuple[float, float]:
    """Return the best validation MSE over the Lasso path fitted on training rows, and its alpha."""
    train, valid = split == "train", split == "valid"
    scale = y[train].std() or 1.0
    z = v1._standardize(x, train)
    errors = [
        np.mean(
            (
                Lasso(alpha=a, max_iter=20_000, tol=1e-6).fit(z[train], y[train] / scale).predict(z[valid]) * scale
                - y[valid]
            )
            ** 2
        )
        for a in v1.ALPHAS
    ]
    i = int(np.nanargmin(errors))
    return float(errors[i]), float(v1.ALPHAS[i])


def _ols_valid_mse(x, y, split) -> tuple[float, None]:
    """Return the validation MSE of least squares fitted on the training rows; there is no penalty to choose."""
    train, valid = split == "train", split == "valid"
    z = np.column_stack([np.ones(len(y)), v1._standardize(x, train)])
    coef, *_ = np.linalg.lstsq(z[train], y[train], rcond=None)
    return float(np.mean((z[valid] @ coef - y[valid]) ** 2)), None


class Greedy:
    """The greedy baseline of one task: raw inputs plus a validation-chosen prefix of forward-selected generic
    features, as the ten-task suite builds it, fitted with the pilot's Lasso or with least squares."""

    def __init__(self, data, regressor: str = "lasso"):
        if regressor not in v1.REGRESSORS:
            raise ValueError(f"regressor must be one of {sorted(v1.REGRESSORS)}, got {regressor!r}")
        self.regressor = regressor
        self.data = data
        self.split = np.asarray(data.split)
        self.y = data.target.to_numpy(dtype=float)
        order = np.concatenate([np.flatnonzero(self.split == s) for s in ("train", "valid", "test")])
        n_train = int((self.split == "train").sum())
        frame = data.features.iloc[order].reset_index(drop=True)
        columns = _Columns(frame, n_train, "law")
        ranked = columns.forward(self.y[order][:n_train])
        back = np.argsort(order)
        generic = {name: columns.values[name][back] for name in ranked}
        raw = v1._design(data.features, [], self.split == "train")[0]
        with threadpool_limits(limits=1), np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            validate = _valid_mse if regressor == "lasso" else _ols_valid_mse
            scores = [
                validate(self._stack(raw, [generic[n] for n in ranked[:k]]), self.y, self.split)
                for k in range(len(ranked) + 1)
            ]
        k = int(np.argmin([s[0] for s in scores]))
        self.names, self.alpha = ranked[:k], scores[k][1]
        self.columns = [generic[n] for n in self.names]
        self.mse = self._fit_mse([])["mse"]

    @staticmethod
    def _stack(base, extra):
        return np.column_stack([base, *extra]) if extra else base

    def _fit_mse(self, formulas: list[str]) -> dict:
        x, valid = v1._design(self.data.features, formulas, self.split == "train")
        with threadpool_limits(limits=1), np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            mse = v1.REGRESSORS[self.regressor](self._stack(x, self.columns), self.y, self.split)
        return {"mse": mse, "valid": valid}

    def score(self, formulas: list[str]) -> dict:
        """Score a set added to the greedy design; the ratio is its out-of-range MSE over greedy's own."""
        if not formulas:
            return {"mse": self.mse, "ratio": 1.0, "valid": []}
        fit = self._fit_mse(formulas)
        ratio = fit["mse"] / self.mse if self.mse > 0 else 1.0
        return {**fit, "ratio": ratio if np.isfinite(ratio) else float("inf")}

    def readable(self) -> list[str]:
        """Name the chosen generic features in the formula grammar's style."""
        out = []
        for name in self.names:
            kind, *fields = name.split("/")
            out.append(GENERIC_NAMES.get(kind, kind + "({0})").format(*fields))
        return out

    def summary(self) -> str:
        """Describe greedy's out-of-fold errors on the training rows only, by thirds of each input's range."""
        if self.regressor != "lasso":
            raise ValueError("The prompt summary describes the Lasso baseline; build Greedy with regressor='lasso'")
        train = np.flatnonzero(self.split == "train")
        raw = v1._design(self.data.features, [], self.split == "train")[0]
        x = self._stack(raw, self.columns)[train]
        y = self.y[train]
        prediction = np.empty_like(y)
        folds = KFold(FOLDS, shuffle=True, random_state=SEED)
        with threadpool_limits(limits=1), warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for fit, held in folds.split(x):
                mean, sd = x[fit].mean(axis=0), x[fit].std(axis=0)
                sd[sd == 0] = 1.0
                scale = y[fit].std() or 1.0
                model = Lasso(alpha=self.alpha, max_iter=20_000, tol=1e-6).fit((x[fit] - mean) / sd, y[fit] / scale)
                prediction[held] = model.predict((x[held] - mean) / sd) * scale
        residual = y - prediction
        spread = y.std() or 1.0
        r2 = 1 - float(np.sum(residual**2) / np.sum((y - y.mean()) ** 2))
        lines = [
            "Baseline: Lasso on the raw inputs"
            + (" plus " + ", ".join(self.readable()) if self.names else "")
            + f". Out of fold on the training rows it explains {100 * r2:.0f}% of the variance.",
            "Its mean error (actual minus predicted, % of the target's spread) in the low, middle and high third of "
            "each input's training range:",
        ]
        frame = self.data.features.iloc[train]
        for field in frame.columns:
            values = frame[field].to_numpy(dtype=float)
            cuts = np.quantile(values, [1 / 3, 2 / 3])
            bins = np.digitize(values, cuts)
            means = [100 * residual[bins == b].mean() / spread if np.any(bins == b) else 0.0 for b in range(3)]
            lines.append(f"{field}: " + " / ".join(f"{m:+.0f}%" for m in means))
        return "\n".join(lines)


def messages(card: dict, summary: str) -> list[dict]:
    """Render a card with greedy's error summary, asking for formulas that fix what it misses, or []."""
    inputs = json.dumps(card["inputs"], ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    parts = [
        card["title"],
        card["description"],
        "Exact input identifiers with their meanings and units: " + inputs,
        summary,
        INSTRUCTION,
        suite.EXAMPLE,
    ]
    return [{"role": "system", "content": suite.SYSTEM}, {"role": "user", "content": "\n".join(parts)}]


def _request(task: dict) -> dict:
    greedy = Greedy(task["data"])
    return {
        "id": task["id"],
        "messages": messages(task["card"], greedy.summary()),
        "greedy": greedy.readable(),
    }


def prepare(directory: Path, suite_cache: Path, domain_cache: Path) -> dict:
    """Freeze the tasks and prompts; refuse any training card that names an evaluation input or word."""
    train = build_tasks(training_families(), TRAIN_COUNT, TRAIN_SEED)
    for task in train:
        violations = law_tasks.card_violations(task["card"])
        if violations:
            raise ValueError(f"Training card {task['id']} contains evaluation terms {violations}")
    evaluation = v1.eval_tasks(suite_cache, domain_cache)
    with ProcessPoolExecutor(WORKERS) as pool:
        train_requests = list(pool.map(_request, train, chunksize=8))
        eval_requests = list(pool.map(_request, evaluation, chunksize=2))
    requests = {
        "experiment": EXPERIMENT,
        "samples": QWEN_SAMPLES,
        "train": train_requests,
        "eval": [r for r in eval_requests if not r["id"].startswith("real/")],
        "real": [r for r in eval_requests if r["id"].startswith("real/")],
    }
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "requests.json", requests)
    return requests


def prepare_fresh(directory: Path, count: int = FRESH_COUNT, seed: int = FRESH_SEED) -> dict:
    """Freeze prompts for new training-family tasks no tuned model has seen, under the sampler's ``eval`` key."""
    fresh = build_tasks(training_families(), count, seed)
    seen = {r["id"] for r in read_json(directory.parent / "law-v2" / "requests.json")["train"]}
    overlap = seen & {t["id"] for t in fresh}
    if overlap:
        raise ValueError(f"Fresh tasks repeat training tasks: {sorted(overlap)[:3]}")
    with ProcessPoolExecutor(WORKERS) as pool:
        prompts = list(pool.map(_request, fresh, chunksize=8))
    requests = {"experiment": EXPERIMENT, "samples": QWEN_SAMPLES, "train": [], "eval": prompts, "real": []}
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "requests.json", requests)
    return requests


def _rewards(job: tuple[dict, list[str], str]) -> tuple[str, list[float], list[float]]:
    task, completions, regressor = job
    greedy = Greedy(task["data"], regressor)
    ratios = [greedy.score(v1.extract_formulas(c))["ratio"] for c in completions]
    return task["id"], [v1.grpo_reward(r) for r in ratios], ratios


def reward_spread(
    directory: Path, labels: list[str], count: int = FRESH_COUNT, seed: int = FRESH_SEED, regressor: str = "lasso"
) -> dict:
    """Measure how much each model's replies to one fresh task differ in reward, the signal GRPO ranks.

    The reward is minus the log of the error ratio against greedy fitted by ``regressor``, clipped as in the first
    pilot's GRPO. A reply whose ratio exceeds 10 counts as a blow-up, the case the clip caps.
    """
    tasks = {t["id"]: t for t in build_tasks(training_families(), count, seed)}
    out = {}
    for label in labels:
        replies: dict[str, list[str]] = {}
        for row in read_json(directory / f"eval-{label}.json")["rows"]:
            replies.setdefault(row["id"], []).append(row["completion"])
        jobs = [(tasks[i], c, regressor) for i, c in replies.items()]
        with ProcessPoolExecutor(WORKERS) as pool:
            scored = list(pool.map(_rewards, jobs, chunksize=4))
        rewards = {i: r for i, r, _ in scored}
        ratios = np.concatenate([q for _, _, q in scored])
        spreads = np.array([max(r) - min(r) for r in rewards.values()])
        deviations = np.array([np.std(r) for r in rewards.values()])
        out[label] = {
            "groups": len(rewards),
            "median_spread": float(np.median(spreads)),
            "median_sd": float(np.median(deviations)),
            "tied_share": float(np.mean(spreads < 1e-9)),
            "mean_reward": float(np.mean([np.mean(r) for r in rewards.values()])),
            "distinct_replies": float(np.mean([len(set(c)) for c in replies.values()])),
            "blow_up_share": float(np.mean(ratios > 10)),
            "tasks_with_blow_up": float(np.mean([any(np.asarray(q) > 10) for _, _, q in scored])),
        }
    return out


def frontier(directory: Path, workers: int = 10) -> dict:
    """Ask Claude for one feature set per training prompt and save the raw trace; it is never regenerated."""
    output = directory / "frontier-trace.json"
    if output.exists():
        raise FileExistsError("A frontier trace already exists")
    requests = read_json(directory / "requests.json")
    jobs = [(t, k) for t in requests["train"] for k in range(FRONTIER_SAMPLES)]
    with ThreadPoolExecutor(workers) as pool:
        replies = list(pool.map(lambda job: call_frontier(job[0]["messages"]), jobs))
    rows = [{"id": t["id"], "sample": k, **reply} for (t, k), reply in zip(jobs, replies, strict=True)]
    trace = {"experiment": EXPERIMENT, "rows": rows, "cost_usd": sum(r.get("total_cost_usd") or 0 for r in rows)}
    write_json(output, trace)
    return trace


def select_formulas(greedy: Greedy, candidates: list[str]) -> dict:
    """Forward-select up to three candidate formulas, each cutting the current out-of-range MSE by 10% or more and by
    at least 1% of greedy's own.

    Formulas are judged one at a time against greedy, so a set's useful formula never carries a redundant one; the
    result is empty when nothing helps.
    """
    pool = list(dict.fromkeys(candidates))
    chosen, current = [], greedy.mse
    while len(chosen) < MAX_FEATURES and pool:
        scored = []
        for formula in pool:
            fit = greedy.score([*chosen, formula])
            if formula in fit["valid"]:
                scored.append((fit["mse"], len(formula), formula))
        if not scored:
            break
        mse, _, best = min(scored)
        if not (mse <= GAIN_THRESHOLD * current and current - mse >= MIN_ABSOLUTE_GAIN * greedy.mse):
            break
        chosen.append(best)
        current = mse
        pool.remove(best)
    return {"formulas": chosen, "ratio": current / greedy.mse if greedy.mse > 0 else 1.0}


def _select(job: tuple[dict, list[str], str]) -> dict:
    task, candidates, regressor = job
    return {"id": task["id"], **select_formulas(Greedy(task["data"], regressor), candidates)}


def build_sft(directory: Path, name: str = "sft", regressor: str = "lasso") -> dict:
    """Write SFT rows: each training prompt with the formulas selected against the greedy baseline fitted by
    ``regressor``, the empty array when none helped. The prompts are unchanged, so only the targets differ."""
    requests = {r["id"]: r for r in read_json(directory / "requests.json")["train"]}
    train = build_tasks(training_families(), TRAIN_COUNT, TRAIN_SEED)
    candidates: dict[str, list[str]] = {t["id"]: [] for t in train}
    for row in read_json(directory / "qwen-train.json")["rows"]:
        candidates[row["id"]].extend(v1.extract_formulas(row["completion"]))
    for row in read_json(directory / "frontier-trace.json")["rows"]:
        if row.get("result") and not row.get("is_error"):
            candidates[row["id"]].extend(v1.extract_formulas(row["result"]))
    with ProcessPoolExecutor(WORKERS) as pool:
        selected = list(pool.map(_select, [(t, candidates[t["id"]], regressor) for t in train], chunksize=4))
    rng = np.random.default_rng(SEED)
    held = set(rng.choice(len(train), int(v1.SFT_TEST_SHARE * len(train)), replace=False).tolist())
    splits: dict[str, list[dict]] = {"train": [], "test": []}
    for i, pick in enumerate(selected):
        reply = json.dumps(pick["formulas"], ensure_ascii=False)
        row = {"messages": [*requests[pick["id"]]["messages"], {"role": "assistant", "content": reply}]}
        splits["test" if i in held else "train"].append(row)
    out = directory / name
    out.mkdir(parents=True, exist_ok=True)
    for split_name, rows in splits.items():
        (out / f"{split_name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    sizes = [len(p["formulas"]) for p in selected]
    summary = {
        "rows": {k: len(v) for k, v in splits.items()},
        "formulas_per_target": {str(k): sizes.count(k) for k in range(MAX_FEATURES + 1)},
        "stories": len({t["id"].rsplit("/", 1)[0] for t in train}),
        "regressor": regressor,
        "selected": selected,
    }
    write_json(directory / f"{name}-summary.json", summary)
    return {k: v for k, v in summary.items() if k != "selected"}


def _task_scores(job: tuple[dict, list[str], str]) -> tuple[str, dict]:
    task, completions, regressor = job
    greedy = Greedy(task["data"], regressor)
    sets = [v1.extract_formulas(c) for c in completions]
    results = [greedy.score(s) for s in sets]
    logs = [float(np.log(min(max(r["ratio"], 1e-6), 1e6))) for r in results]
    declined = [c.strip().strip("`").strip().removeprefix("json").strip() == "[]" for c in completions]
    return task["id"], {
        "mean_log_ratio": float(np.mean(logs)),
        "pass_rate": float(np.mean([r["ratio"] <= GAIN_THRESHOLD for r in results])),
        "declined_rate": float(np.mean(declined)),
        "unread_rate": float(np.mean([not s and not d for s, d in zip(sets, declined, strict=True)])),
        "sets": [{"formulas": s, "ratio": r["ratio"]} for s, r in zip(sets, results, strict=True)],
    }


def evaluate(tasks: list[dict], generations: dict[str, dict], regressor: str = "lasso") -> dict:
    """Score each model's replies against the greedy baseline fitted by ``regressor`` and compare each model with the
    first, by task bootstrap."""
    labels = list(generations)
    by_model = {}
    for label, trace in generations.items():
        replies: dict[str, list[str]] = {}
        for row in trace["rows"]:
            replies.setdefault(row["id"], []).append(row["completion"])
        with ProcessPoolExecutor(WORKERS) as pool:
            by_model[label] = dict(pool.map(_task_scores, [(t, replies.get(t["id"], []), regressor) for t in tasks]))
    groups = {
        "held_out_synthetic": [t["id"] for t in tasks if t["family"] != "real"],
        "real": [t["id"] for t in tasks if t["family"] == "real"],
    }
    metrics = ("mean_log_ratio", "pass_rate", "declined_rate", "unread_rate")
    summary = {}
    for group, ids in groups.items():
        summary[group] = {
            label: {k: float(np.mean([by_model[label][i][k] for i in ids])) for k in metrics} for label in labels
        }
        for label in labels[1:]:
            for metric in ("mean_log_ratio", "pass_rate"):
                diff = np.array([by_model[label][i][metric] - by_model[labels[0]][i][metric] for i in ids])
                summary[group][f"{label}_minus_{labels[0]}_{metric}"] = v1._bootstrap(diff)
    return {"experiment": EXPERIMENT, "baseline": f"greedy_{regressor}", "summary": summary, "tasks": by_model}


def main():
    """Run one stage: prepare, fresh, frontier, sft, evaluate or spread."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fresh", "frontier", "sft", "evaluate", "spread"))
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--suite-cache", type=Path)
    parser.add_argument("--domain-cache", type=Path)
    parser.add_argument("--models", nargs="*", default=["base", "tuned"], help="generation files eval-<label>.json")
    parser.add_argument("--name", default="sft", help="SFT folder name")
    parser.add_argument("--output", default="scorecard.json")
    parser.add_argument("--regressor", choices=tuple(v1.REGRESSORS), default="lasso", help="model that scores a set")
    args = parser.parse_args()
    if args.stage == "prepare":
        requests = prepare(args.directory, args.suite_cache, args.domain_cache)
        logger.info("%d train, %d eval and %d real prompts", *(len(requests[k]) for k in ("train", "eval", "real")))
    elif args.stage == "fresh":
        logger.info("%d fresh prompts", len(prepare_fresh(args.directory)["eval"]))
    elif args.stage == "spread":
        result = reward_spread(args.directory, args.models, regressor=args.regressor)
        write_json(args.directory / args.output, result)
        logger.info("%s", json.dumps(result, indent=2))
    elif args.stage == "frontier":
        logger.info("frontier cost $%.2f", frontier(args.directory)["cost_usd"])
    elif args.stage == "sft":
        logger.info("%s", build_sft(args.directory, args.name, args.regressor))
    else:
        tasks = v1.eval_tasks(args.suite_cache, args.domain_cache)
        generations = {m: read_json(args.directory / f"eval-{m}.json") for m in args.models}
        result = evaluate(tasks, generations, args.regressor)
        write_json(args.directory / args.output, result)
        logger.info("%s", json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
