"""Turns line data into scored series and events. Pure functions: no I/O, no clock."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import LineConfig
from .source import LineData
from .spc import nelson, robust_limits, trimmed_mean_std

EVENT_COLUMNS = ["kind", "lot_id", "part", "subject", "finished_at", "value", "z", "reason"]


@dataclass
class Result:
    series: pd.DataFrame  # every measurement with its limits and z score
    events: pd.DataFrame  # EVENT_COLUMNS


def score_metrics(cfg: LineConfig, data: LineData, by_part: bool = True) -> pd.DataFrame:
    """Score each measurement against limits from the first `baseline_lots` of its group.

    `by_part=False` pools all parts. It is a deliberately naive baseline for evaluation.
    """
    df = data.measurements.merge(data.lots, on="lot_id").sort_values(["finished_at", "lot_id"])
    out = []
    for _, g in df.groupby(["metric", "part"] if by_part else ["metric"], sort=True):
        g = g.reset_index(drop=True)
        n_base = cfg.baseline_lots if by_part else cfg.baseline_lots * len(cfg.parts)
        limits = robust_limits(g["value"].iloc[:n_base])
        if len(g) <= n_base or limits is None:
            continue  # not enough history: stay silent rather than guess
        z = limits.z(g["value"])
        monitored = np.arange(len(g)) >= n_base
        hits = nelson(np.where(monitored, z, 0.0), cfg.nelson_rules)
        g["z"], g["center"] = z, limits.center
        g["lower"], g["upper"] = limits.lower, limits.upper
        g["monitored"] = monitored
        g["rules"] = [",".join(str(r) for r in hits if hits[r][i]) for i in range(len(g))]
        out.append(g)
    if not out:
        return pd.DataFrame(columns=[*df.columns, "z", "center", "lower", "upper",
                                     "monitored", "rules"])
    return pd.concat(out, ignore_index=True)


def yield_events(cfg: LineConfig, data: LineData) -> pd.DataFrame:
    """Statistical yield limit (SYL) and statistical bin limit (SBL), per part."""
    units = data.defects.pivot(index="lot_id", columns="code", values="units").fillna(0)
    df = data.lots.merge(units, left_on="lot_id", right_index=True)
    df = df.sort_values(["finished_at", "lot_id"])
    df["yield"] = 1 - df[list(cfg.defect_codes)].sum(axis=1) / df["qty"]
    rows = []
    for part, g in df.groupby("part"):
        base, live = g.iloc[:cfg.baseline_lots], g.iloc[cfg.baseline_lots:]
        syl = trimmed_mean_std(base["yield"])
        if syl is not None:
            z = syl.z(live["yield"])
            for (_, r), zi in zip(live.iterrows(), z):
                if zi < -3:
                    rows.append(("yield", r.lot_id, part, "TOTAL", r.finished_at, r["yield"], zi,
                                 f"yield {r['yield']:.2%} below SYL {syl.lower:.2%}"))
        for code in cfg.defect_codes:
            sbl = trimmed_mean_std(base[code] / base["qty"])
            if sbl is None:
                continue
            rate = live[code] / live["qty"]
            for (_, r), p, zi in zip(live.iterrows(), rate, sbl.z(rate)):
                if zi > 3 and (p - sbl.center) * r.qty >= cfg.sbl_min_units:
                    rows.append(("yield", r.lot_id, part, code, r.finished_at, p, zi,
                                 f"{code} {p:.2%} above SBL {sbl.upper:.2%}"))
    return pd.DataFrame(rows, columns=EVENT_COLUMNS)


def run(cfg: LineConfig, data: LineData, by_part: bool = True) -> Result:
    series = score_metrics(cfg, data, by_part)
    hit = series[series["rules"] != ""] if len(series) else series
    spc = pd.DataFrame({
        "kind": "spc", "lot_id": hit["lot_id"], "part": hit["part"], "subject": hit["metric"],
        "finished_at": hit["finished_at"], "value": hit["value"], "z": hit["z"],
        "reason": "Nelson rule " + hit["rules"].astype(str),
    }, columns=EVENT_COLUMNS)
    frames = [f for f in (spc, yield_events(cfg, data)) if len(f)]
    events = pd.concat(frames, ignore_index=True) if frames else spc
    return Result(series, events.sort_values(["finished_at", "lot_id"], ignore_index=True))
