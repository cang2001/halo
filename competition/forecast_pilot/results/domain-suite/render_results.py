"""Render the ten-task comparison from a scorecard and its paired predictions."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

TASKS = (
    ("Measured conditions", "auto", "Vehicle fuel economy"),
    ("Measured conditions", "abalone", "Abalone rings"),
    ("Measured conditions", "wine", "Red wine quality"),
    ("Measured conditions", "power", "Power plant output"),
    ("Held-out designs or locations", "yacht", "Yacht resistance"),
    ("Held-out designs or locations", "building", "Building heat load"),
    ("Held-out designs or locations", "forest", "Burned area"),
    ("Rolling forecasts", "appliances", "Appliance energy"),
    ("Rolling forecasts", "traffic", "16:00 road traffic"),
    ("Rolling forecasts", "co2", "Weekly CO₂"),
)


def summarize(directory):
    score = json.loads((directory / "scorecard.json").read_bytes())
    rows = []
    for setting, task, title in TASKS:
        result = score["tasks"][task]
        methods, comparisons = result["methods"], result["comparisons"]
        panel = pd.read_csv(directory / result["predictions_file"], dtype={"group": str}, float_precision="round_trip")
        baseline = methods["classical_champion"]
        conventional = [k for k in methods if k in {"raw", "greedy", "full", "hgb"} or k.startswith("naive_")]
        best_test = min(conventional, key=lambda k: methods[k]["mse"])
        variance = panel.target.var(ddof=0)
        row = {
            "task": task,
            "label": title,
            "setting": setting,
            "test_rows": result["n_test"],
            "test_groups": result["n_groups"],
            "incumbent": baseline["candidate"],
            "raw_mse": methods["raw"]["mse"],
            "incumbent_mse": baseline["mse"],
            "incumbent_r2": 1 - baseline["mse"] / variance,
            "lowest_observed_conventional_test_model": best_test,
            "qwen_gain_over_raw_pct": comparisons["qwen_raw_policy_vs_raw"]["percent"],
            "qwen_gain_over_linear_incumbent_pct": comparisons["qwen_lasso_policy_vs_lasso_champion"]["percent"],
        }
        baseline_error = (panel.classical_champion - panel.target) ** 2
        for arm in ("qwen", "codex"):
            name = f"{arm}_policy"
            fit = methods[name]
            delta = comparisons[f"{name}_vs_classical_champion"]
            change = (baseline_error - (panel[name] - panel.target) ** 2).groupby(panel.group).sum()
            row.update(
                {
                    f"{arm}_choice": fit["candidate"],
                    f"{arm}_mse": fit["mse"],
                    f"{arm}_r2": 1 - fit["mse"] / variance,
                    f"{arm}_gain_pct": delta["percent"],
                    f"{arm}_lower_95_pct": 100 * delta["lower"],
                    f"{arm}_upper_95_pct": 100 * delta["upper"],
                    f"{arm}_lower_995_pct": 100 * delta["familywise_lower"],
                    f"{arm}_upper_995_pct": 100 * delta["familywise_upper"],
                    f"{arm}_improved_groups": int((change > 0).sum()),
                    f"{arm}_tied_groups": int((change == 0).sum()),
                    f"{arm}_worse_groups": int((change < 0).sum()),
                    f"{arm}_gain_over_same_basis_without_formulas_pct": comparisons[f"{name}_vs_{arm}_parent_basis"][
                        "percent"
                    ],
                    f"{arm}_gain_over_lowest_observed_conventional_test_mse_pct": 100
                    * (1 - fit["mse"] / methods[best_test]["mse"]),
                    f"{arm}_used_classical_fallback": fit["used_classical_fallback"],
                    f"{arm}_active_proposed_formulas": " | ".join(fit["active_formulas"]),
                    f"{arm}_practical_gate": result["gates"][arm]["viable"],
                }
            )
        rows.append(row)
    return rows


def plot(rows, destination):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.6), sharey=True, layout="constrained")
    positions = (11.5, 10.5, 9.5, 8.5, 7, 6, 5, 3.5, 2.5, 1.5)
    for ax, arm, title, color in zip(
        axes, ("qwen", "codex"), ("Untuned Qwen3-4B", "Codex reference proposals"), ("#175788", "#70345e"), strict=True
    ):
        ax.set_title(title, loc="left", fontsize=13, fontweight="bold")
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e2e5e8", linewidth=0.6)
        ax.axvline(0, lw=1, color="#687784")
        ax.axvline(10, lw=1, ls="--", color="#966419")
        for row, y in zip(rows, positions, strict=True):
            if row[f"{arm}_used_classical_fallback"]:
                ax.plot(0, y, "o", ms=5.8, mfc="white", mec="#78838b", mew=1.4, zorder=3)
            else:
                lo, hi = row[f"{arm}_lower_995_pct"], row[f"{arm}_upper_995_pct"]
                ax.hlines(y, lo, hi, lw=2.1, color=color, zorder=2)
                ax.plot([lo, hi], [y, y], "|", ms=7, color=color)
                ax.plot(row[f"{arm}_gain_pct"], y, "o", ms=6.8, mfc=color, mec="white", mew=0.7)
        for boundary in (7.75, 4.25):
            ax.axhline(boundary, color="#dce2e6", lw=0.8)
        ax.tick_params(axis="y", length=0, pad=6)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#a3acb3")
    axes[0].set_yticks(positions, [row["label"] for row in rows])
    axes[0].set_ylim(0.8, 12.3)
    fig.suptitle("Held-out MSE reduction vs. the validation-selected baseline (%)", fontsize=14)
    legend = [
        Line2D([], [], marker="o", lw=2, color="#454e58", label="Features selected, 99.5% paired interval"),
        Line2D([], [], marker="o", ls="none", mfc="white", mec="#78838b", label="Baseline retained"),
        Line2D([], [], ls="--", color="#966419", label="10% threshold"),
    ]
    fig.legend(handles=legend, loc="outside lower center", ncol=3, frameon=False, fontsize=9)
    fig.savefig(destination, dpi=165, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Directory containing the test scorecard and paired predictions.")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary = summarize(args.results)
    with (args.output / "task-summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    plot(summary, args.output / "viability.png")
