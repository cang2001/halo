"""Plot the prespecified one-feature comparisons from the archived scorecard."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def plot(scorecard, destination):
    data = json.loads(scorecard.read_bytes())
    design = "market_updated_vix"
    labels = {
        "qwen": "Untuned Qwen (primary)",
        "starting": "Starting Lasso",
        "vix_level": "VIX level",
        "log_vix": "Log VIX",
        "log_vix_market_return": "Log VIX and market return",
        "dictionary": "34-column dictionary",
    }
    comparisons = {c["comparator"]: c["statistics"] for c in data["contrasts"] if c["candidate"] == design}
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    for i, name in enumerate(labels):
        stats = comparisons[name]
        if stats is None:
            ax.text(0, i, "Comparison unavailable", va="center", fontsize=9)
            continue
        interval = next(item for item in stats["intervals"] if item["block_length"] == 63)
        point = stats["gain"]
        color = "#1d527d" if name == "qwen" else "#47756e"
        ax.hlines(i, interval["lower"], interval["upper"], color=color, linewidth=2)
        ax.plot(point, i, marker="o", color=color, markersize=7)
    ax.axvline(0, color="#727983", linewidth=1, linestyle="--", zorder=0)
    ax.set_yticks(range(len(labels)), labels.values())
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.grid(axis="x", alpha=0.15)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=10)
    ax.set_xlabel("Reduction in pooled mean squared error relative to each comparator", labelpad=9)
    ax.set_title("Market-updated VIX versus alternative forecasts", loc="left", fontsize=14, pad=10)
    fig.tight_layout(pad=1.2)
    fig.savefig(destination, dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scorecard", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    plot(arguments.scorecard, arguments.output)
