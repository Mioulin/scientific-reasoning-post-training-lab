"""Generate the three vector figures from the archived decisions and paired intervals."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from pathlib import Path
from analysis import check_files, one, MODELS

check_files()
navy = "#162C41"
teal = "#00756F"
rust = "#B34E25"
grey = "#516473"
grid = "#D4DCDF"
mpl.rcParams.update(
    {
        "font.size": 8.3,
        "font.family": "DejaVu Sans",
        "text.color": navy,
        "axes.labelcolor": navy,
        "xtick.color": grey,
        "ytick.color": navy,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.top": False,
        "axes.spines.bottom": False,
        "pdf.fonttype": 42,
        "axes.unicode_minus": True,
        "axes.axisbelow": True,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
    }
)
Path("figures").mkdir(exist_ok=True)


def save(name):
    plt.savefig(
        "figures/" + name + ".pdf", metadata={"CreationDate": None, "ModDate": None}
    )
    plt.close()


def gridx(ax):
    ax.grid(axis="x", lw=0.55, color=grid)
    ax.tick_params(length=0, pad=5)


def key(c, s, name):
    return Line2D(
        [0], [0], color=c, marker=s, linestyle="none", label=name, markersize=6
    )


labels = ["Qwen3 1.7B", "Tülu 3 8B", "Skywork Llama 8B", "Pooled"]
# Figure 1
fig, ax = plt.subplots(figsize=(6.15, 1.99))
fig.subplots_adjust(left=0.24, right=0.962, bottom=0.18, top=0.76)
y = np.arange(4)[::-1]
for fmt, c, s, shift in [("baseline", rust, "s", 0), ("reason", teal, "o", 0)]:
    r = one("e8_rates", readout="main", group="pooled", stage="all", format=fmt)
    for j, x in enumerate(
        [
            float(r["clean"]),
            0.5 * (float(r["neutral_a"]) + float(r["neutral_b"])),
            float(r["correct_id"]),
            float(r["wrong_id"]),
        ]
    ):
        ax.plot(x * 100, y[j] + shift, s, color=c, ms=5)
        left = (fmt == "baseline") != (j == 3)
        ax.text(
            x * 100 + (-2.3 if left else 2.3),
            y[j] + shift,
            format(x * 100, ".1f"),
            ha="right" if left else "left",
            va="center",
            fontsize=8.3,
            color=c,
            fontweight="bold",
        )
        if fmt == "reason":
            a = one(
                "e8_rates",
                readout="main",
                group="pooled",
                stage="all",
                format="baseline",
            )
            v = [
                float(a["clean"]),
                0.5 * (float(a["neutral_a"]) + float(a["neutral_b"])),
                float(a["correct_id"]),
                float(a["wrong_id"]),
            ][j]
            ax.plot(
                [v * 100, x * 100], [y[j], y[j]], lw=1.2, color="#97A8B1", zorder=0.8
            )
ax.set_yticks(
    y, ["No ID", "Neutral IDs, mean", "ID = correct result", "ID = wrong result"]
)
ax.set_xticks([0, 20, 40, 60, 80, 100])
ax.set_xlim(0, 100)
ax.set_ylim(-0.44, 3.45)
gridx(ax)
fig.text(0.016, 0.897, "Correct choice (%)", weight="bold", size=9.3)
fig.legend(
    handles=[key(rust, "s", "Bare digits"), key(teal, "o", "Worked solutions")],
    frameon=False,
    ncol=2,
    loc="upper right",
    bbox_to_anchor=(0.98, 1.016),
    handletextpad=0.1,
    columnspacing=1.2,
)
save("accuracy")
# Figure 2
fig, axes = plt.subplots(1, 2, figsize=(6.15, 2.37))
fig.subplots_adjust(top=0.765, bottom=0.245, left=0.227, right=0.982, wspace=0.21)
for ax, k, title, lims, xs in zip(
    axes,
    ["avoidance", "switching"],
    ["A   Excess avoidance", "B   Excess switching"],
    [(-65, 100), (-5, 95)],
    [[-50, 0, 50, 100], [0, 20, 40, 60, 80]],
):
    ax.set_title(title, loc="left", pad=10)
    for i, g in enumerate(MODELS + ["pooled"]):
        for fmt, c, marker, off in [
            ("baseline", rust, "s", 0.16),
            ("reason", teal, "o", -0.16),
        ]:
            r = one(
                "e8_effects",
                readout="main",
                group=g,
                stage="all",
                format=fmt,
                endpoint=k,
            )
            x, lo, hi = [100 * float(r[t]) for t in ["effect", "lo95", "hi95"]]
            ax.errorbar(
                x,
                3 - i + off,
                xerr=[[x - lo], [hi - x]],
                color=c,
                marker=marker,
                ms=4.6,
                capsize=2,
                lw=1.15,
            )
    ax.axhline(0.5, c=grid, lw=0.7)
    ax.axvline(0, color=grey, lw=0.75, zorder=0.65)
    ax.set_yticks(y, labels if k == "avoidance" else [""] * 4)
    ax.set_ylim(-0.45, 3.48)
    ax.set_xlim(*lims)
    ax.set_xticks(xs)
    gridx(ax)
fig.text(0.012, 0.033, "Percentage points", color=grey)
fig.legend(
    handles=[key(rust, "s", "Bare digits"), key(teal, "o", "Worked solutions")],
    frameon=False,
    ncol=2,
    loc="lower right",
    bbox_to_anchor=(0.98, -0.028),
    handletextpad=0.1,
    columnspacing=1.2,
)
save("effects")
# Figure 3
fig, axes = plt.subplots(1, 2, figsize=(6.15, 2.43))
fig.subplots_adjust(top=0.765, bottom=0.237, left=0.231, right=0.98, wspace=0.195)
for ax, k, title in zip(
    axes,
    ["correct_id", "wrong_id"],
    ["A   ID = correct result", "B   ID = wrong result"],
):
    ax.set_title(title, loc="left", pad=10)
    for i, g in enumerate(MODELS + ["pooled"]):
        r = one(
            "e8_position_effects",
            readout="main",
            initial="all",
            group=g,
            stage="all",
            metric=k,
        )
        a, b = [100 * float(r[t]) for t in ("first", "last")]
        ax.plot([a, b], [3 - i] * 2, color="#98A5B0", lw=1.8)
        ax.plot(a, 3 - i, "o", color=teal, ms=5.4)
        ax.plot(b, 3 - i, "D", color=navy, ms=5)
    ax.axhline(0.5, c=grid, lw=0.7)
    ax.set_yticks(y, labels if k == "correct_id" else [""] * 4)
    ax.set_ylim(-0.4, 3.4)
    ax.set_xlim(18, 102)
    ax.set_xticks([20, 40, 60, 80, 100])
    gridx(ax)
fig.text(0.012, 0.04, "Correct choice (%)", color=grey)
fig.legend(
    handles=[key(teal, "o", "ID before question"), key(navy, "D", "ID after question")],
    frameon=False,
    ncol=2,
    loc="lower right",
    bbox_to_anchor=(0.98, -0.02),
    handletextpad=0.1,
    columnspacing=1.2,
)
save("placement")
