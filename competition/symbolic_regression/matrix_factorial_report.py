"""Create local factorial reports from collected text artifacts; imports no model or Halo code."""

import argparse
import hashlib
import importlib
import json
import math
import random
from pathlib import Path

CELLS = ("original", "cookbook_sft", "grpo_only", "sft_grpo")
LABELS = {"original": "Original", "cookbook_sft": "Cookbook SFT", "grpo_only": "GRPO only", "sft_grpo": "SFT + GRPO"}
GRID = (("original", "grpo_only"), ("cookbook_sft", "sft_grpo"))


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def _mean(values):
    return sum(values) / len(values) if values else None


def _quantile(values, fraction):
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def paired_delta(cells: dict, coefficients: dict[str, float], metric: str, *, draws: int = 4000) -> dict | None:
    """Paired task bootstrap, stratified by seen/held-out task partition; not training-seed uncertainty."""
    if any(cell not in cells for cell in coefficients):
        return None
    identifiers = list(cells[next(iter(coefficients))]["task_metrics"])
    if any(set(cells[cell]["task_metrics"]) != set(identifiers) for cell in coefficients):
        raise ValueError("Factorial cells have different final task sets")
    deltas = {
        identifier: sum(
            weight * cells[cell]["task_metrics"][identifier][metric] for cell, weight in coefficients.items()
        )
        for identifier in identifiers
    }
    partitions = {}
    for identifier in identifiers:
        partition = cells[next(iter(coefficients))]["task_metrics"][identifier]["task_partition"]
        partitions.setdefault(partition, []).append(identifier)
    rng = random.Random(20261214)
    bootstrap = []
    for _ in range(draws):
        sample = [rng.choice(group) for group in partitions.values() for _ in range(len(group))]
        bootstrap.append(_mean([deltas[identifier] for identifier in sample]))
    return {
        "metric": metric,
        "tasks": len(identifiers),
        "delta": _mean(list(deltas.values())),
        "task_bootstrap_95pct": [_quantile(bootstrap, 0.025), _quantile(bootstrap, 0.975)],
        "bootstrap_draws": draws,
        "coefficients": coefficients,
    }


def build_report(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    result, launch, status = (read_json(run_dir / name) for name in ("result.json", "launch.json", "status.json"))
    expected_cells = result.get("expected_cells", launch.get("expected_cells", list(CELLS)))
    if not isinstance(expected_cells, list) or tuple(expected_cells) not in (
        CELLS, ("original", "cookbook_sft", "sft_grpo"),
    ):
        raise ValueError("Report requires the full factorial or sequential SFT-to-GRPO cell contract")
    model = result.get("model", launch.get("model"))
    revision = result.get("revision", launch.get("revision"))
    cells, source_hashes, contracts = {}, {}, set()
    for cell in CELLS:
        path = run_dir / "evaluations" / cell / "summary.json"
        summary = read_json(path) or result.get("cells", {}).get(cell, {})
        if not summary:
            continue
        if cell not in expected_cells:
            raise ValueError("Collected result contains an unrequested experiment cell")
        provenance = summary["provenance"]
        if provenance.get("cell") != cell or provenance.get("stage") != "final" or not summary.get("test_rows_scored"):
            raise ValueError("Collected cell is not the matching final-evaluation result")
        if (
            model is not None and provenance.get("model") != model
            or revision is not None and provenance.get("revision") != revision
        ):
            raise ValueError("Collected cells differ from the declared model or revision")
        contracts.add(
            (
                provenance.get("protocol_manifest_sha256"),
                provenance.get("dataset_manifest_sha256"),
                provenance.get("model"),
                provenance.get("revision"),
                provenance.get("seed"),
                provenance.get("samples_per_task"),
            )
        )
        if path.exists():
            source_hashes[str(path.relative_to(run_dir))] = hashlib.sha256(path.read_bytes()).hexdigest()
        tasks = {}
        for task in summary["tasks"]:
            identifier = task["task_id"]
            if identifier in tasks:
                raise ValueError("Duplicate final task in a collected cell")
            selected = task["selected_test"]
            tasks[identifier] = {
                "task_partition": task["task_partition"],
                "family": task.get("family_audit_only"),
                "selected_coverage": selected["coverage_1pct"] if selected else 0.0,
                "all8_coverage": task["mean_all8_test_coverage_1pct"],
                "selected_expression": task.get("selected_expression"),
            }
        cells[cell] = {
            "label": LABELS[cell],
            "provenance": provenance,
            "all_tasks": summary["all_tasks"],
            "by_task_partition": summary["by_task_partition"],
            "task_metrics": tasks,
            "test_status_counts": summary.get("test_status_counts", {}),
        }
    if len(contracts) > 1:
        raise ValueError("Collected cells differ in frozen model, task protocol, or matched sampling")
    if cells:
        provenance = next(iter(cells.values()))["provenance"]
        model = provenance["model"]
        revision = provenance["revision"]
    training = {}
    for cell in (name for name in CELLS[2:] if name in expected_cells):
        directory = run_dir / "training" / cell
        record = read_json(directory / "training_result.json") or result.get("training", {}).get(cell, {})
        training[cell] = {
            "result": record,
            "validation_history": read_jsonl(directory / "validation_history.jsonl"),
            "step_metrics": read_jsonl(directory / "step_metrics.jsonl"),
        }
    comparisons = {}
    for name, coefficients in {
        "cookbook_sft_effect_without_grpo": {"cookbook_sft": 1, "original": -1},
        "grpo_effect_without_sft": {"grpo_only": 1, "original": -1},
        "grpo_effect_after_sft": {"sft_grpo": 1, "cookbook_sft": -1},
        "interaction": {"sft_grpo": 1, "cookbook_sft": -1, "grpo_only": -1, "original": 1},
    }.items():
        comparisons[name] = {
            metric: paired_delta(cells, coefficients, metric) for metric in ("selected_coverage", "all8_coverage")
        }
    budget = result.get("budget_contract", launch.get("budget_contract", {}))
    elapsed = None
    if status.get("finished_at_unix") is not None and launch.get("created_at_unix") is not None:
        elapsed = max(0, status["finished_at_unix"] - launch["created_at_unix"])
    upper_cost = None
    if elapsed is not None and budget.get("hourly_cost_ceiling_with_margin") is not None:
        upper_cost = elapsed / 3600 * budget["hourly_cost_ceiling_with_margin"] + budget.get(
            "storage_network_and_shutdown_reserve_dollars", 0
        )
    state = "PARTIAL / INCOMPLETE"
    if result.get("completed") is True and set(cells) == set(expected_cells):
        state = "COMPLETED"
    elif (
        launch.get("run_id")
        and not status
        and not result.get("error")
        and not any((run_dir / name).exists() for name in ("collection.json", "collection_error.json"))
    ):
        state = "RUNNING"
    return {
        "run_dir": str(run_dir),
        "run_id": launch.get("run_id"),
        "status": state,
        "model": model or "Qwen/Qwen3-32B",
        "revision": revision,
        "expected_cells": expected_cells,
        "not_requested_cells": [cell for cell in CELLS if cell not in expected_cells],
        "primary_metric": "mean_selected_test_coverage_1pct",
        "target_selected_coverage": 0.95,
        "returncode": status.get("returncode"),
        "cells": cells,
        "missing_cells": [cell for cell in expected_cells if cell not in cells],
        "training": training,
        "comparisons": comparisons,
        "budget": budget,
        "wall_seconds": elapsed,
        "conservative_cost_upper_estimate": upper_cost,
        "source_summaries_sha256": source_hashes,
        "failure": result.get("error"),
        "uncertainty_scope": "Stratified paired task bootstrap; excludes training-seed and repeated-generation uncertainty",
    }


def _percent(value):
    return "missing" if value is None else f"{100 * value:.3f}%"


def render_text(report: dict) -> str:
    lines = [
        f"{report['status']}: {len(report['expected_cells'])}-cell {report['model'].split('/')[-1]} numeric-matrix experiment",
        f"Run: {report['run_id']}",
        "",
        "Rows: Cookbook SFT no/yes. Columns: GRPO no/yes.",
        "Metric: stabilized 1% relative-error coverage; missing cells are not zero.",
        "Primary target: 95% coverage for the validation-selected formula. All-eight mean is secondary.",
    ]
    for label, metric in (
        ("Validation-selected candidate", "mean_selected_test_coverage_1pct"),
        ("Mean across all eight candidates", "mean_all8_test_coverage_1pct"),
    ):
        lines.extend(["", label, "                   GRPO no          GRPO yes"])
        for index, row in enumerate(GRID):
            values = [
                "not requested" if cell not in report["expected_cells"]
                else _percent(report["cells"].get(cell, {}).get("all_tasks", {}).get(metric))
                for cell in row
            ]
            lines.append(f"Cookbook SFT {'yes' if index else 'no ':3}   {values[0]:16} {values[1]}")
    lines.extend(["", "Measured cell details:"])
    for cell in CELLS:
        record = report["cells"].get(cell)
        if record is None:
            lines.append(f"  {LABELS[cell]}: " + ("missing" if cell in report["expected_cells"] else "not requested"))
            continue
        stats = record["all_tasks"]
        lines.append(
            f"  {LABELS[cell]}: {stats['tasks']} tasks, {stats['candidates']} candidates; valid={_percent(stats['valid_candidate_fraction'])}"
        )
        lines.append(
            f"    Truncated={stats.get('truncated_candidates', 0)}, unclosed thinking={stats.get('thinking_unclosed_candidates', 0)}, numerical test failures={record['test_status_counts'].get('test_numerical_failure', 0)}"
        )
        lines.append(
            f"    All-eight NMSE={stats.get('mean_all8_test_nmse')}; valid-candidate NMSE={stats.get('mean_valid_candidates_test_nmse')}; candidates without test metrics={stats.get('candidates_without_test_metrics')}"
        )
        for partition, values in record["by_task_partition"].items():
            lines.append(
                f"    {partition}: selected={_percent(values['mean_selected_test_coverage_1pct'])}, all-eight={_percent(values['mean_all8_test_coverage_1pct'])}"
            )
    lines.extend(["", "Paired effects (percentage points; 95% task-bootstrap interval):"])
    for name, metrics in report["comparisons"].items():
        for metric, estimate in metrics.items():
            if estimate:
                low, high = estimate["task_bootstrap_95pct"]
                lines.append(
                    f"  {name}, {metric}: {100 * estimate['delta']:+.3f} [{100 * low:+.3f}, {100 * high:+.3f}] (n={estimate['tasks']} tasks)"
                )
    lines.extend(["", "Training and checkpoint selection:"])
    for cell, details in report["training"].items():
        record = details["result"]
        lines.append(f"  {LABELS[cell]}: " + ("no training result recorded" if not record else ""))
        for key in (
            "completed",
            "optimizer_steps",
            "actual_updates",
            "fresh_rollout_rounds",
            "best_step",
            "selected_initial_policy",
            "last_validation_step",
            "last_validated",
            "stop_reason",
            "elapsed_seconds",
            "best_validation_reward",
            "best_adapter_path",
            "last_adapter_path",
        ):
            if key in record:
                lines.append(f"    {key}: {record[key]}")
        lines.append(f"    Recorded fixed-validation checkpoints: {len(details['validation_history'])}")
    budget = report["budget"]
    lines.extend(
        [
            "",
            f"Requested app budget: ${budget.get('budget_dollars', 'not recorded')}",
            f"Measured app wall seconds: {report['wall_seconds']}",
            f"Conservative resource-rate cost upper estimate: {report['conservative_cost_upper_estimate']}",
            "The cost estimate is not a Modal invoice; previous experiments are excluded.",
            "",
            f"Frozen design: {len(report['expected_cells'])} cells share 12 final tasks, eight samples, full 144-row numeric matrices and decoding.",
            "Coefficients fit only visible rows. Candidate selection uses 48 valid rows before 48 test rows are scored.",
            "Six separate task-validation matrices select checkpoints by mean reward over all eight candidates.",
            "Final tasks exclude all exploratory pilot tasks, checkpoint tasks and training tasks.",
            "Invalid/truncated candidates count as zero coverage; undefined NMSE is never replaced by zero.",
            "Coverage: abs(error)<=0.01*max(abs(y),0.001*RMS(y_fit),1e-12); this is not arithmetic accuracy.",
            "A validation plateau or exhausted budget is not evidence that training converged.",
            report["uncertainty_scope"] + ". Twelve tasks and one training seed support only a limited comparison.",
        ]
    )
    if report["failure"]:
        lines.extend(
            ["", "The experiment did not complete cleanly; inspect failure.txt/result.json for the recorded error."]
        )
    return "\n".join(lines) + "\n"


def render_plot(report: dict, path: Path) -> None:
    matplotlib = importlib.import_module("matplotlib")
    matplotlib.use("Agg")
    plt = importlib.import_module("matplotlib.pyplot")
    np = importlib.import_module("numpy")
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5), gridspec_kw={"width_ratios": [1, 1, 1.6]})
    for axis, title, key in zip(
        axes[:2],
        ("Validation-selected formula\nTarget: 95% coverage", "All eight candidates\nSecondary metric"),
        ("mean_selected_test_coverage_1pct", "mean_all8_test_coverage_1pct"),
        strict=True,
    ):
        values = [
            [report["cells"].get(cell, {}).get("all_tasks", {}).get(key, float("nan")) * 100 for cell in row]
            for row in GRID
        ]
        color = plt.get_cmap("Blues").copy()
        color.set_bad("#e6e6e6")
        axis.imshow(np.asarray(values), cmap=color, vmin=0, vmax=100)
        for row in range(2):
            for column in range(2):
                value = values[row][column]
                label = (
                    "Not requested" if GRID[row][column] not in report["expected_cells"]
                    else ("Missing" if not math.isfinite(value) else f"{value:.2f}%")
                )
                axis.text(
                    column,
                    row,
                    label,
                    ha="center",
                    va="center",
                    color="white" if math.isfinite(value) and value > 55 else "#172b4d",
                    fontsize=13,
                )
        axis.set_xticks([0, 1], ["GRPO no", "GRPO yes"])
        axis.set_yticks([0, 1], ["SFT no", "SFT yes"])
        axis.set_title(title)
    plotted = False
    for cell, details in report["training"].items():
        points = []
        for row in details["validation_history"]:
            step = row.get("step", row.get("optimizer_step", row.get("global_step")))
            metric = row.get("mean_all8_valid_reward", row.get("all_tasks", {}).get("mean_all8_valid_reward"))
            if isinstance(step, (int, float)) and isinstance(metric, (int, float)) and math.isfinite(metric):
                points.append((step, metric))
        if points:
            points.sort()
            axes[2].plot(
                [point[0] for point in points], [point[1] for point in points], marker="o", label=LABELS[cell]
            )
            plotted = True
    if plotted:
        axes[2].legend(frameon=False)
    else:
        axes[2].text(
            0.5, 0.5, "No fixed-validation history collected", ha="center", va="center", transform=axes[2].transAxes
        )
    axes[2].set(
        xlabel="Optimizer updates",
        ylabel="Mean reward over all 8 candidates",
        title="Fixed checkpoint-validation tasks",
        ylim=(0, 1),
    )
    axes[2].grid(alpha=0.2)
    figure.suptitle(f"{report['model'].split('/')[-1]} matrix symbolic regression · {report['status']}", fontsize=14)
    figure.text(
        0.5,
        0.01,
        "Primary target: 95% selected-formula coverage (stabilized 1% error); 12 final tasks. Invalid candidates count as zero. No convergence claim.",
        ha="center",
        fontsize=9,
    )
    figure.tight_layout(rect=(0, 0.05, 1, 0.91))
    figure.savefig(path, dpi=180)
    plt.close(figure)


def write_report(run_dir: Path, *, plot: bool = True) -> dict:
    run_dir = Path(run_dir)
    report = build_report(run_dir)
    (run_dir / "factorial_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (run_dir / "RESULTS.txt").write_text(render_text(report))
    if plot:
        render_plot(report, run_dir / "factorial_results.png")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    write_report(args.run_dir, plot=not args.no_plot)


if __name__ == "__main__":
    main()
