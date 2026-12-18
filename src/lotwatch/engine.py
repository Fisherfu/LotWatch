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


def _basis(cfg: LineConfig, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Slice [start, stop) of the lots that set the limits for each lot of one part.

    Fixed: the part's first `baseline_lots`, for every later lot. Rolling: the part's lots
    finished in the `yield_window_days` before the lot, never the lot itself or anything later.
    A lot whose basis is too small gets an empty slice.
    """
    n = len(t)
    if cfg.yield_window_days is None:
        start, stop = np.zeros(n, int), np.full(n, cfg.baseline_lots)
        stop[np.arange(n) < cfg.baseline_lots] = 0
        return start, stop
    start = np.searchsorted(t, t - np.timedelta64(pd.Timedelta(days=cfg.yield_window_days)),
                            side="left")
    stop = np.searchsorted(t, t, side="left")
    stop[stop - start < cfg.baseline_lots] = start[stop - start < cfg.baseline_lots]
    return start, stop


def yield_events(cfg: LineConfig, data: LineData) -> pd.DataFrame:
    """Statistical yield limit (SYL) and statistical bin limit (SBL), per part."""
    units = data.defects.pivot(index="lot_id", columns="code", values="units").fillna(0)
    df = data.lots.merge(units, left_on="lot_id", right_index=True)
    df = df.sort_values(["finished_at", "lot_id"])
    df["yield"] = 1 - df[list(cfg.defect_codes)].sum(axis=1) / df["qty"]
    rows = []
    for part, g in df.groupby("part"):
        t = g["finished_at"].to_numpy()
        qty = g["qty"].to_numpy(float)
        yields = g["yield"].to_numpy(float)
        rates = {c: g[c].to_numpy(float) / qty for c in cfg.defect_codes}
        lots, done = g["lot_id"].to_numpy(), g["finished_at"].to_numpy()
        start, stop = _basis(cfg, t)
        cache: dict[tuple[int, int], tuple] = {}
        for i in range(len(g)):
            if stop[i] <= start[i]:
                continue
            key = (int(start[i]), int(stop[i]))
            if key not in cache:  # a fixed basis is computed once
                sl = slice(*key)
                cache[key] = (trimmed_mean_std(yields[sl]),
                              {c: trimmed_mean_std(rates[c][sl]) for c in cfg.defect_codes})
            syl, sbl = cache[key]
            finished = pd.Timestamp(done[i])
            if syl is not None and (z := float(syl.z(yields[i]))) < -3:
                rows.append(("yield", lots[i], part, "TOTAL", finished, yields[i], z,
                             f"yield {yields[i]:.2%} below SYL {syl.lower:.2%}"))
            for code in cfg.defect_codes:
                limit, rate = sbl[code], rates[code][i]
                if limit is None:
                    continue
                z = float(limit.z(rate))
                if z > 3 and (rate - limit.center) * qty[i] >= cfg.sbl_min_units:
                    rows.append(("yield", lots[i], part, code, finished, rate, z,
                                 f"{code} {rate:.2%} above SBL {limit.upper:.2%}"))
    out = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    return out.sort_values(["finished_at", "lot_id"], ignore_index=True) if len(out) else out


def high_risk_events(cfg: LineConfig, data: LineData) -> pd.DataFrame:
    """A lot in the far tails of its part's recent history: a cue to sample more, not a verdict.

    The history is the same part's lots finished in the `high_risk_window_days` before this lot;
    the tails together hold `high_risk_tail` of it. Under a stable process this flags about that
    share of lots by design, which is why it is meant to trigger extra sampling. It needs at
    least 2 / `high_risk_tail` lots of history to resolve the tails at all.
    """
    df = data.measurements.merge(data.lots, on="lot_id").sort_values(["finished_at", "lot_id"])
    window = pd.Timedelta(days=cfg.high_risk_window_days)
    low, high = cfg.high_risk_tail / 2, 1 - cfg.high_risk_tail / 2
    rows = []
    for (metric, part), g in df.groupby(["metric", "part"], sort=True):
        t = g["finished_at"].to_numpy()
        v = g["value"].to_numpy(float)
        starts = np.searchsorted(t, t - window, side="left")
        ends = np.searchsorted(t, t, side="left")  # strictly earlier lots only
        for i in range(len(g)):
            history = v[starts[i]:ends[i]]
            if len(history) < cfg.high_risk_min_lots:
                continue
            # Weibull plotting positions, so a new lot from the same process falls outside
            # with probability `high_risk_tail`; the default positions would flag ~50% more.
            lo, hi = np.quantile(history, [low, high], method="weibull")
            if lo <= v[i] <= hi:
                continue
            limits = robust_limits(history)
            z = float(limits.z(v[i])) if limits else np.nan
            side = "below" if v[i] < lo else "above"
            reason = (f"{metric} {v[i]:.4g} {side} the {cfg.high_risk_tail:.0%} tails of "
                      f"{len(history)} lots in {cfg.high_risk_window_days:g} days")
            rows.append(("high_risk", g["lot_id"].iloc[i], part, metric, g["finished_at"].iloc[i],
                         v[i], z, reason))
    return pd.DataFrame(rows, columns=EVENT_COLUMNS)


def drift_events(cfg: LineConfig, series: pd.DataFrame) -> pd.DataFrame:
    """A station's out-of-control rate rising month on month, per part.

    Checked once a day is over: the share of monitored measurements beyond 3 sigma in the
    last `drift_window_days`, against the window before. It must rise by `drift_min_increase`
    with at least `drift_min_metrics` metrics worse (or all, if the station has fewer). The same
    station and part is not reported again for `drift_cooldown_days`.

    An event is stamped at the end of the day it was checked on, the moment it became known;
    a day the data does not yet cover to its end is not checked.
    """
    live = series[series["monitored"]] if len(series) else series
    if live.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    live = live.assign(ooc=(live["z"].abs() > 3).astype(int),
                       day=live["finished_at"].dt.normalize())
    w = int(cfg.drift_window_days)
    now = series["finished_at"].max()
    rows = []
    for station in cfg.stations:
        need = min(cfg.drift_min_metrics, len(station.metrics))
        for part, g in live[live["metric"].isin(station.metrics)].groupby("part"):
            days = pd.date_range(g["day"].min(), g["day"].max(), freq="D")
            # Daily totals, then sums over the windows that end with each day.
            ooc = g.pivot_table(index="day", columns="metric", values="ooc", aggfunc="sum")
            n = g.pivot_table(index="day", columns="metric", values="ooc", aggfunc="count")
            ooc = ooc.reindex(index=days, columns=list(station.metrics)).fillna(0).to_numpy()
            n = n.reindex(index=days, columns=list(station.metrics)).fillna(0).to_numpy()
            lots = g.groupby("day")["lot_id"].nunique().reindex(days).fillna(0).to_numpy()
            last = g.groupby("day")[["lot_id", "finished_at"]].last().reindex(days).ffill()

            def window_sum(a: np.ndarray, lag: int) -> np.ndarray:
                c = np.concatenate([np.zeros((1, *a.shape[1:])), np.cumsum(a, axis=0)])
                i = np.arange(len(a)) + 1 - lag
                return c[np.clip(i, 0, None)] - c[np.clip(i - w, 0, None)]

            ooc_recent, ooc_before = window_sum(ooc, 0), window_sum(ooc, w)
            n_recent, n_before = window_sum(n, 0), window_sum(n, w)
            lots_recent, lots_before = window_sum(lots, 0), window_sum(lots, w)
            quiet_until = None
            for d in range(2 * w - 1, len(days)):
                day_end = days[d] + pd.Timedelta(days=1)
                if day_end > now:
                    break
                if quiet_until is not None and d < quiet_until:
                    continue
                if min(lots_recent[d], lots_before[d]) < cfg.drift_min_lots:
                    continue
                rate_recent = ooc_recent[d].sum() / n_recent[d].sum()
                rate_before = ooc_before[d].sum() / n_before[d].sum()
                with np.errstate(invalid="ignore", divide="ignore"):
                    worse = int(np.sum(ooc_recent[d] / n_recent[d] > ooc_before[d] / n_before[d]))
                rise = rate_recent - rate_before
                if rise < cfg.drift_min_increase or worse < need:
                    continue
                reason = (f"{station.code} out-of-control rate {rate_before:.1%} -> "
                          f"{rate_recent:.1%} over {cfg.drift_window_days:g} days, "
                          f"{worse} of {len(station.metrics)} metrics worse")
                rows.append(("drift", last["lot_id"].iloc[d], part, station.code, day_end,
                             rate_recent, rise, reason))
                quiet_until = d + 1 + int(cfg.drift_cooldown_days)
    return pd.DataFrame(rows, columns=EVENT_COLUMNS)


def run(cfg: LineConfig, data: LineData, by_part: bool = True) -> Result:
    series = score_metrics(cfg, data, by_part)
    frames = []
    if "spc" in cfg.alert_kinds and len(series):
        hit = series[series["rules"] != ""]
        frames.append(pd.DataFrame({
            "kind": "spc", "lot_id": hit["lot_id"], "part": hit["part"], "subject": hit["metric"],
            "finished_at": hit["finished_at"], "value": hit["value"], "z": hit["z"],
            "reason": "Nelson rule " + hit["rules"].astype(str),
        }, columns=EVENT_COLUMNS))
    if "yield" in cfg.alert_kinds:
        frames.append(yield_events(cfg, data))
    if "high_risk" in cfg.alert_kinds:
        frames.append(high_risk_events(cfg, data))
    if "drift" in cfg.alert_kinds:
        frames.append(drift_events(cfg, series))
    frames = [f for f in frames if len(f)]
    events = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=EVENT_COLUMNS)
    return Result(series, events.sort_values(["finished_at", "lot_id"], ignore_index=True))
