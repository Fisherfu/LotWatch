"""Gate candidate monitoring rules (input -> output relations) before they go live.

A rule such as "mould temperature drives part weight" earns a place in a line's config only if
it passes three gates, all computed within part, because parts differ in recipe and in output:

1. False discovery rate: Benjamini-Hochberg q below `fdr` over every candidate tested.
2. Month-to-month stability: the within-part correlation keeps its sign in at least
   `stable_share` of the months with enough lots.
3. Within-part effect: |within-part r| at least `min_r`, with the same sign in every part.

Pooled correlation and eta squared are reported, never used to decide: parts can create a pooled
correlation out of nothing, or reverse a real one (Simpson's paradox).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class Gates:
    fdr: float = 0.05
    stable_share: float = 0.75
    min_months: int = 3
    min_month_lots: int = 20
    min_r: float = 0.15
    min_part_lots: int = 10


def _within(frame: pd.DataFrame, x: str, y: str) -> tuple[np.ndarray, np.ndarray]:
    """Values centred on their own part's mean."""
    grouped = frame.groupby("part")[[x, y]]
    centred = frame[[x, y]] - grouped.transform("mean")
    return centred[x].to_numpy(float), centred[y].to_numpy(float)


def _r(a: np.ndarray, b: np.ndarray) -> float:
    denominator = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    return float((a * b).sum() / denominator) if denominator > 0 else 0.0


def within_part(frame: pd.DataFrame, x: str, y: str) -> tuple[float, float]:
    """Within-part correlation and its two-sided p-value (part as a fixed effect)."""
    a, b = _within(frame, x, y)
    r = _r(a, b)
    dof = len(frame) - frame["part"].nunique() - 1
    if dof < 1 or abs(r) >= 1:
        return r, 0.0 if abs(r) >= 1 else 1.0
    t = r * np.sqrt(dof / (1 - r ** 2))
    return r, float(2 * stats.t.sf(abs(t), dof))


def eta_squared(frame: pd.DataFrame, y: str) -> float:
    """Share of the variance of y explained by part alone."""
    total = ((frame[y] - frame[y].mean()) ** 2).sum()
    between = (frame.groupby("part")[y].transform("mean") - frame[y].mean()) ** 2
    return float(between.sum() / total) if total > 0 else 0.0


def validate(frame: pd.DataFrame, candidates: list[tuple[str, str]],
             gates: Gates = Gates()) -> pd.DataFrame:
    """One row per candidate (x, y) with every statistic and gate.

    `frame` has one row per lot: `part`, `finished_at`, and a column per variable. Pass only
    lots finished before the rules go live: the gates must not see the period they will monitor.
    """
    month = frame["finished_at"].dt.to_period("M")
    rows = []
    for x, y in candidates:
        d = frame[["part", x, y]].assign(month=month).dropna()
        r, p = within_part(d, x, y)
        monthly = [within_part(g, x, y)[0] for _, g in d.groupby("month")
                   if len(g) >= gates.min_month_lots]
        same = [np.sign(m) == np.sign(r) for m in monthly]
        per_part = [_r(*_within(g, x, y)) for _, g in d.groupby("part")
                    if len(g) >= gates.min_part_lots]
        pooled = stats.pearsonr(d[x], d[y]) if d[x].std() > 0 and d[y].std() > 0 else None
        rows.append({
            "x": x, "y": y, "lots": len(d),
            "pooled_r": float(pooled.statistic) if pooled else 0.0,
            "pooled_p": float(pooled.pvalue) if pooled else 1.0,
            "within_r": r, "p": p, "eta2_y": eta_squared(d, y),
            "months": len(monthly), "months_same_sign": float(np.mean(same)) if same else 0.0,
            "parts_same_sign": all(np.sign(v) == np.sign(r) for v in per_part),
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["q"] = stats.false_discovery_control(out["p"].to_numpy(), method="bh")
    out["gate_fdr"] = out["q"] < gates.fdr
    out["gate_stable"] = (out["months"] >= gates.min_months) & (
        out["months_same_sign"] >= gates.stable_share)
    out["gate_within"] = (out["within_r"].abs() >= gates.min_r) & out["parts_same_sign"]
    out["passed"] = out["gate_fdr"] & out["gate_stable"] & out["gate_within"]
    return out
