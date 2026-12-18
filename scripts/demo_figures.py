"""Draw the README figure on the synthetic DEMO-A line: parts mixed together hide a shift.

    pip install -e ".[plots]"
    python scripts/demo_figures.py

The injected fault's lots are read from the simulator's labels to shade them; the engine never
sees those labels. Every number on the figure is computed here.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tep_figures import AXIS, INK, INK_2, SERIES_1, SERIES_2, tidy

from lotwatch.config import load_lines
from lotwatch.engine import score_metrics
from lotwatch.simulate import SyntheticSource

SERIES_3 = "#00b894"  # categorical slot 3; slots 1 to 3 validate as a set for scatter


def parts_hide_shift(out: Path, metric: str = "wall_mm", part: str = "P-200",
                     fault: str = "F2", span: tuple[int, int] = (480, 740)) -> None:
    cfg = load_lines("configs")["DEMO-A"]
    source = SyntheticSource(cfg)
    data = source.fetch()
    order = {lot: i for i, lot in enumerate(data.lots["lot_id"])}
    bad = set(source.truth.loc[source.truth["fault_id"] == fault, "lot_id"])
    first, last = min(order[x] for x in bad), max(order[x] for x in bad)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, by_part in zip(axes, (False, True)):
        s = score_metrics(cfg, data, by_part)
        s = s[s["metric"] == metric].assign(i=lambda d: d["lot_id"].map(order))
        caught_all = int((s.loc[s["lot_id"].isin(bad), "rules"] != "").sum())
        if by_part:
            s = s[s["part"] == part]
        caught = int((s.loc[s["lot_id"].isin(bad), "rules"] != "").sum())
        n_bad = int(s["lot_id"].isin(bad).sum())
        view = s[s["i"].between(*span)]
        ax.axvspan(first - 0.5, last + 0.5, color=AXIS, alpha=0.35, linewidth=0,
                   label=f"injected parameter step, lots {first} to {last}")
        colors = {"P-100": SERIES_1, "P-200": SERIES_2, "P-300": SERIES_3}
        for name, g in view.groupby("part"):
            ax.scatter(g["i"], g["value"], s=14, color=colors[name], linewidths=0.6,
                       edgecolors="white", label=name, zorder=3)
        lim = view.iloc[0]
        for level, label in ((lim["upper"], "+3σ"), (lim["center"], "centre"),
                             (lim["lower"], "−3σ")):
            ax.axhline(level, color=INK_2, linewidth=1.1, linestyle=(0, (6, 4)), zorder=2)
            ax.text(span[1] + 4, level, f"{label} {level:.2f}", va="center", ha="left",
                    color=INK_2, fontsize=8)
        ax.set_xlim(span[0] - 2, span[1] + 2)
        ax.set_xlabel("lot")
        tidy(ax)
        ax.set_ylabel(metric)
        if by_part:
            ax.set_title(f"{part} alone, its own limits: {caught} of its {n_bad} faulty lots\n"
                         f"(each part on its own limits: {caught_all} of {len(bad)})", color=INK)
        else:
            ax.set_title(f"All parts, one set of limits: {caught} of {n_bad} faulty lots\n",
                         color=INK)
            ax.set_ylim(lim["lower"] - 0.15, lim["upper"] + 0.15)
            legend = ax.legend(loc="upper left", frameon=True, markerscale=1.4,
                               handletextpad=0.4, ncol=2, bbox_to_anchor=(0.0, 0.97),
                               columnspacing=1.0, facecolor="white", edgecolor="none",
                               framealpha=1.0)
            legend.set_zorder(4)
    fig.suptitle("Part-to-part differences hide a shift that each part's own limits catch",
                 x=0.01, ha="left", y=1.03, fontsize=11, fontweight="semibold")
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="docs")
    args = parser.parse_args()
    np.seterr(all="ignore")
    parts_hide_shift(Path(args.out) / "parts_hide_shift.png")
