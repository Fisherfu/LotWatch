"""Draw the README figure for causal triage: asking again later, as an alert grows.

    pip install -e ".[plots]"
    python scripts/causal_figures.py          # about 5 minutes: 480 cases are rebuilt

Every number is computed here by `evaluate.evaluate_later`; the truth is used for scoring only.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from demo_figures import SERIES_3
from tep_figures import INK, SERIES_1, SERIES_2, tidy

from lotwatch.config import load_lines
from lotwatch.evaluate import INVESTIGATORS, evaluate_later

METHODS = {  # colour follows the method in every panel
    "causal (adjusted effects)": ("causal triage", SERIES_1),
    "rules on agent tools": ("rules on the agent's tools", SERIES_2),
    "triage (asked lot)": ("rule-based triage", SERIES_3),
}


def later(out: Path) -> None:
    _, answers = evaluate_later(load_lines("configs"), {k: INVESTIGATORS[k] for k in METHODS})
    answers["named"] = answers["answer"] != "none"
    asks = sorted(answers["ask"].unique())
    lots = answers.groupby("ask")["lots_since_first_flag"].median()
    n = answers.groupby("ask")["case"].nunique().iloc[0]

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for key, (label, color) in METHODS.items():
        a = answers[answers["investigator"] == key]
        correct = 100 * a.groupby("ask")["correct"].mean()
        precision = 100 * a[a["named"]].groupby("ask")["correct"].mean()
        for ax, values in ((left, correct), (right, precision)):
            ax.plot(asks, values.reindex(asks), color=color, linewidth=2, marker="o",
                    markersize=6, markeredgecolor="white", markeredgewidth=1.2, label=label,
                    zorder=3)
        left.annotate(f"{correct.iloc[0]:.0f}%", (asks[0], correct.iloc[0]),
                      xytext=(-8, 0), textcoords="offset points", ha="right", va="center",
                      color=INK, fontsize=8)
        left.annotate(f"{correct.iloc[-1]:.0f}%", (asks[-1], correct.iloc[-1]),
                      xytext=(8, 0), textcoords="offset points", ha="left", va="center",
                      color=INK, fontsize=8)
    left.set_title(f"Cases answered correctly ({n} fault cases at each point)", color=INK)
    right.set_title("When it names a cause, the share that is right", color=INK)
    for ax in (left, right):
        tidy(ax)
        ax.set_ylim(0, 105)
        ax.set_xlim(asks[0] - 0.9, asks[-1] + 0.9)
        ax.set_xticks(asks, [f"{k}\n({lots[k]:g} lots later)" if k > 1 else f"{k}\n(first flag)"
                             for k in asks])
        ax.set_xlabel("asked at the fault's n-th flagged lot (median lots after the first flag)")
        ax.yaxis.set_major_formatter(lambda y, _: f"{y:.0f}%")
    right.legend(loc="lower right", frameon=False)
    fig.suptitle("Causal triage never names a wrong cause. Two lots after the first flag it "
                 "matches the rules; from the fifth flagged lot on it is right every time",
                 x=0.01, ha="left", y=1.02, fontsize=11, fontweight="semibold")
    fig.tight_layout(w_pad=3)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("docs"))
    later(parser.parse_args().out / "causal_later.png")
