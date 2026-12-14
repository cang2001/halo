"""Plot recovered matrix-GRPO artifacts as a standalone PNG, without contacting Modal."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def render(run_dir: Path, output: Path | None = None) -> Path:
    run_dir = Path(run_dir).resolve()
    output = output or run_dir / "matrix-results.png"
    evaluations = [
        (label, read_json(run_dir / phase / "summary.json").get("all_tasks", {}))
        for label, phase in (("Before GRPO", "before"), ("After GRPO", "after"))
    ]
    evaluations = [(label, stats) for label, stats in evaluations if stats]
    rounds = [read_json(path) for path in sorted((run_dir / "training").glob("round-*-rewards.json"))]
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.3), layout="constrained")
    axis = axes[0]
    colors = ("#4067a6", "#de8b38")
    if evaluations:
        width = 0.32
        for index, (label, stats) in enumerate(evaluations):
            values = [100 * stats[key] for key in ("mean_all8_test_coverage_1pct", "mean_selected_test_coverage_1pct")]
            positions = [position + (index - (len(evaluations) - 1) / 2) * width for position in range(2)]
            bars = axis.bar(positions, values, width=width, label=label, color=colors[index])
            axis.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
        axis.set_xticks([0, 1], ["Mean of all 8 samples", "Validation-selected formula"])
        axis.legend(frameon=False)
        counts = ", ".join(f"{label}: {stats['tasks']} tasks" for label, stats in evaluations)
        axis.set_title("Held-out stabilized 1% error coverage\n" + counts, fontsize=11)
    else:
        axis.text(0.5, 0.5, "No completed evaluation recovered", ha="center", va="center", transform=axis.transAxes)
        axis.set_title("Held-out evaluation unavailable")
    axis.set_ylabel("Test points within tolerance (%)")
    axis.set_ylim(0, 108)
    axis.grid(axis="y", alpha=0.2)
    axis.set_axisbelow(True)
    axis = axes[1]
    if rounds:
        x = [record["round"] + 1 for record in rounds]
        reward = [sum(record["rewards"]) / len(record["rewards"]) for record in rounds]
        mixed = [record["mixed_groups"] / record["groups"] for record in rounds]
        truncated = [record["truncated"] / len(record["rewards"]) for record in rounds]
        axis.plot(x, reward, "o-", label="Mean reward", color="#4067a6")
        axis.plot(x, mixed, "s--", label="Groups with reward variation", color="#47946c")
        axis.plot(x, truncated, "^:", label="Truncated replies", color="#ba5b55")
        axis.set_xticks(x)
        axis.legend(frameon=False, fontsize=9)
    else:
        axis.text(0.5, 0.5, "No completed reward rounds recovered", ha="center", va="center", transform=axis.transAxes)
    axis.set_title("Rollout diagnostics\nDifferent tasks per round; no convergence claim", fontsize=11)
    axis.set_xlabel("Fresh rollout round")
    axis.set_ylabel("Reward or fraction")
    axis.set_ylim(-0.03, 1.07)
    axis.grid(alpha=0.2)
    figure.suptitle("Matrix-only symbolic regression: bounded GRPO pilot", fontsize=14)
    figure.supxlabel(
        "Invalid/truncated candidates count as zero coverage. Selection uses validation rows.\n"
        "Coverage is stabilized relative error, not arithmetic exact-answer accuracy.",
        fontsize=9,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name("." + output.stem + ".tmp.png")
    figure.savefig(temporary, dpi=180, format="png")
    plt.close(figure)
    temporary.replace(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    render(args.run_dir, args.output)


if __name__ == "__main__":
    main()
