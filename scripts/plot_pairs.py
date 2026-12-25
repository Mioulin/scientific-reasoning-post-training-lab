"""Render study figures from the checked report tables."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path("reports/pairs")
INK = "#162D42"
GRAY = "#486073"
TEAL = "#007368"
RED = "#BE4E28"
BLUE = "#3E60A3"
ARM = ["one_sided", "mirrored", "block_balanced"]
LABELS = ["One-sided", "Mirrored", "Block-balanced"]
COLORS = [BLUE, RED, TEAL]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "axes.labelcolor": GRAY,
        "xtick.color": GRAY,
        "ytick.color": INK,
        "font.size": 11,
    }
)


def layout(ax, horizontal=False):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, pad=9)
    ax.grid(axis="x" if horizontal else "y", color="#DCE5EC", lw=0.9)
    ax.set_axisbelow(True)


def main_figure():
    data = json.loads((ROOT / "summary.json").read_text())
    with (ROOT / "metrics.csv").open() as stream:
        runs = list(csv.DictReader(stream))
    fig = plt.figure(figsize=(11.3, 5.1))
    fig.text(0.04, 0.91, "How often did the model get both questions right?", weight="bold", fontsize=18)
    fig.text(
        0.04,
        0.837,
        "Identical answer choices, one changed operand. Each dot is a training seed.",
        color=GRAY,
        fontsize=12,
    )
    ax = fig.add_axes([0.085, 0.245, 0.875, 0.515])
    layout(ax)
    conditions = ["compact", "paraphrase", "indent"]
    for j, (arm, label, color) in enumerate(zip(ARM, LABELS, COLORS, strict=True)):
        xs = [i + (j - 1) * 0.235 for i in range(3)]
        ys = [data[arm]["arithmetic"][c]["joint"] * 100 for c in conditions]
        ax.bar(xs, ys, width=0.19, color=color, alpha=0.18)
        ax.scatter([], [], c=color, s=36, label=label)
        for x, y, c in zip(xs, ys, conditions, strict=True):
            vals = [
                float(r["joint"]) * 100
                for r in runs
                if r["arm"] == arm and r["group"] == "arithmetic" and r["condition"] == c
            ]
            ax.plot([x - 0.09, x + 0.09], [y, y], c=color, linewidth=2)
            ax.scatter(
                [x - 0.049, x, x + 0.049],
                vals,
                facecolors=color,
                edgecolors="white",
                linewidth=0.7,
                s=39,
                zorder=4,
            )
            ax.text(x, max(vals) + 0.51, f"{y:.1f}%", ha="center", weight="bold", color=color)
    ax.set_ylim(0, 10.6)
    ax.set_yticks([0, 2, 4, 6, 8, 10])
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_xticks([0, 1, 2], ["Compact JSON  ·  primary", "Reworded question", "Indented JSON"])
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.045), ncol=3, frameon=False, columnspacing=2.8)
    fig.text(
        0.5,
        0.022,
        "Bars show means over three seeds on the same 192 pairs in 64 blocks. The vertical axis ends at 10.6%.",
        color=GRAY,
        ha="center",
        fontsize=9.5,
    )
    fig.savefig(ROOT / "joint.png", dpi=165)
    plt.close(fig)


def transfer_figure():
    data = json.loads((ROOT / "transfer_summary.json").read_text())["arms"]
    fig = plt.figure(figsize=(11.3, 5.4))
    fig.text(0.04, 0.91, "Does changing an irrelevant number change the winner?", weight="bold", fontsize=17)
    fig.text(
        0.04,
        0.84,
        "New test blocks   /   256 arithmetic questions   /   Mean of three training seeds",
        color=GRAY,
        fontsize=11.5,
    )
    for i, (ctx, label) in enumerate(
        [("prefix", "Familiar prefix  ·  Record ID"), ("suffix", "New suffix  ·  Sample code")]
    ):
        ax = fig.add_axes([0.206 + i * 0.407, 0.267, 0.337, 0.4])
        layout(ax, True)
        ax.set_title(label, fontweight="bold", pad=20, fontsize=12, color=INK)
        for j, a in enumerate(["mirrored", "shuffled", "collision"]):
            d = data[a]["arithmetic"][ctx]
            f, r = d["follows"] * 100, d["reverse"] * 100
            ax.barh(2 - j, f, height=0.45, color=TEAL, label="Follows the number" if j == 0 else "")
            ax.barh(2 - j, r, left=f, height=0.45, color=RED, label="Switches away from it" if j == 0 else "")
            ax.text(f + r + 2, 2 - j, f"{f + r:.1f}%", va="center", fontsize=10.5, fontweight="bold")
        ax.set_xlim(0, 122)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.set_yticks(
            [2, 1, 0], ["No ID in training", "Shuffled IDs", "Balanced matches"] if i == 0 else [""] * 3
        )
    fig.legend(
        *fig.axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.071),
        ncol=2,
        frameon=False,
        columnspacing=3,
    )
    fig.text(
        0.5,
        0.04,
        "Both directions count as switches. A model that always selects the same answer scores zero here.",
        color=GRAY,
        ha="center",
        fontsize=10,
    )
    fig.savefig(ROOT / "transfer.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main_figure()
    transfer_figure()
