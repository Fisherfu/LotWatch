"""Draw the Tennessee Eastman figures in the README.

    pip install -e ".[tep,plots]"
    python scripts/tep_figures.py            # about 4 minutes; downloads the data on first use

Every number on the figures is computed here from the data, none is typed in.
"""

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from lotwatch.spc import nelson
from lotwatch.tep import SAMPLE_MINUTES, load
from lotwatch.tep_evaluate import evaluate, fit_limits

# Light-mode chart tokens: a static image needs one mode.
SURFACE, INK, INK_2 = "#ffffff", "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
SERIES_1, SERIES_2 = "#257de0", "#f47230"  # categorical slots 1 and 2, validated as a pair

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
    "font.size": 9, "text.color": INK, "axes.labelcolor": INK_2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.75, "axes.facecolor": SURFACE,
    "figure.facecolor": SURFACE, "xtick.color": INK_2, "ytick.color": INK_2,
    "xtick.major.size": 0, "ytick.major.size": 0, "axes.titlesize": 10,
    "axes.titleweight": "semibold", "axes.titlelocation": "left",
})


def tidy(ax) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.75)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


def lag1(x: np.ndarray) -> float:
    x = x - x.mean()
    return float((x[1:] * x[:-1]).sum() / (x ** 2).sum())


def false_alarms(folder: Path, out: Path, run: int = 0) -> None:
    """One fault-free testing run: an autocorrelated variable next to an uncorrelated one."""
    limits = fit_limits(load(folder, "fault_free_training"))
    free = load(folder, "fault_free_testing")
    x = np.asarray(free.values[0, run], float)  # (sample, variable)
    hours = np.arange(len(x)) * SAMPLE_MINUTES / 60
    names = ["xmeas_18", "xmeas_15"]
    fig, axes = plt.subplots(2, 1, figsize=(8, 4.6), sharex=True, sharey=True)
    for ax, name in zip(axes, names):
        j = free.variables.index(name)
        z = limits[j].z(x[:, j])
        hit = nelson(z, (2,))[2]
        edges = np.flatnonzero(np.diff(np.concatenate([[0], hit.astype(int), [0]])))
        for start, stop in zip(edges[::2], edges[1::2]):
            ax.axvspan(hours[start], hours[stop - 1] + SAMPLE_MINUTES / 60,
                       color=SERIES_2, alpha=0.18, linewidth=0)
        ax.plot(hours, z, color=SERIES_1, linewidth=1.5, solid_joinstyle="round")
        for level in (-3, 3):
            ax.axhline(level, color=INK_2, linewidth=1.1, linestyle=(0, (6, 4)))
        ax.text(hours[-1], 3.25, "±3σ limits", ha="right", va="bottom", color=INK_2)
        ax.set_title(f"{name}: lag-1 autocorrelation {lag1(x[:, j]):.2f}, "
                     f"rule 2 alarms on {hit.mean():.1%} of samples", color=INK)
        ax.set_ylabel("z score")
        tidy(ax)
    axes[-1].set_xlabel(f"hours (fault-free testing run {run + 1})")
    axes[0].set_ylim(-5, 5)
    handles = [plt.Line2D([], [], color=SERIES_1, linewidth=1.5),
               plt.Rectangle((0, 0), 1, 1, color=SERIES_2, alpha=0.18, linewidth=0)]
    fig.legend(handles, ["z score against fault-free training limits",
                         "Nelson rule 2: nine in a row on one side"],
               loc="upper right", ncol=2, frameon=False, bbox_to_anchor=(0.99, 1.0))
    fig.suptitle("No fault, yet rule 2 alarms most of the time on a slowly wandering variable",
                 x=0.01, ha="left", y=1.04, fontsize=11, fontweight="semibold")
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def detection(folder: Path, out: Path) -> None:
    """Detection rate per fault next to the false alarm rate, for two rule sets."""
    rule_sets = [(1, 2, 5), (1,)]
    results = [evaluate(folder, rules=r) for r in rule_sets]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, rules, (overall, per_fault) in zip(axes, rule_sets, results):
        far = overall["false_alarm_rate"].iloc[0]
        ax.bar(per_fault["fault"], per_fault["detection_rate"] * 100, width=0.6,
               color=SERIES_1, linewidth=0)
        ax.axhline(far * 100, color=INK_2, linewidth=1.1, linestyle=(0, (6, 4)))
        ax.text(20.9, far * 100, f"false alarms\n{far:.1%}", ha="left", va="center",
                color=INK_2, linespacing=1.2)
        title = "Nelson rules " + ", ".join(map(str, rules))
        if rules == (1,):
            near = per_fault[per_fault["detection_rate"] < 2 * far]["fault"]
            title = ("Nelson rule 1 only: faults " + ", ".join(map(str, near))
                     + " stay at the false alarm rate")
        ax.set_title(title, color=INK)
        ax.set_xticks(per_fault["fault"])
        ax.set_xlim(0.3, 20.7)
        ax.set_xlabel("fault")
        tidy(ax)
    axes[0].set_ylabel("samples alarmed after onset (%)")
    axes[0].set_ylim(0, 108)
    fig.suptitle("A bar means something only where it rises above its dashed line",
                 x=0.01, ha="left", y=1.03, fontsize=11, fontweight="semibold")
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/tep")
    parser.add_argument("--out", default="docs")
    args = parser.parse_args()
    folder, out = Path(args.data), Path(args.out)
    false_alarms(folder, out / "tep_false_alarms.png")
    detection(folder, out / "tep_detection.png")
