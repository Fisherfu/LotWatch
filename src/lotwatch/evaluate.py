"""Score the engine against injected faults, over many random seeds."""

import tempfile
from pathlib import Path

import pandas as pd

from .alerts import ingest
from .config import LineConfig
from .engine import run
from .simulate import SyntheticSource
from .store import Store
from .triage import triage, triage_alert


def _one_seed(cfg: LineConfig, seed: int, by_part: bool) -> list[dict]:
    source = SyntheticSource(cfg, seed)
    data = source.fetch()
    result = run(cfg, data, by_part)
    events = result.events[result.events["kind"] == "spc"]
    order = {lot: i for i, lot in enumerate(data.lots["lot_id"])}
    with tempfile.TemporaryDirectory() as tmp:  # group events exactly as production does
        store = Store(Path(tmp) / "eval.sqlite")
        ingest(cfg, store, events)
        alerts = store.alerts()
    rows = []
    for fault_id, t in source.truth.groupby("fault_id"):
        metric, cause = t["metric"].iloc[0], t["cause"].iloc[0]
        hits = events[(events["subject"] == metric) & events["lot_id"].isin(t["lot_id"])]
        row = {"fault": fault_id, "cause": cause, "detected": len(hits) > 0,
               "delay_lots": None, "triage_first": None, "triage_alert": None}
        if len(hits):
            first = hits.iloc[0]["lot_id"]
            row["delay_lots"] = order[first] - order[t["lot_id"].iloc[0]]
            in_fault = set(hits["lot_id"])
            alert = max((a for a in alerts if a["subject"] == metric),
                        key=lambda a: len(in_fault & set(a["lots"])))
            for name, found in (
                ("triage_first", triage(cfg, data, result.series, first, metric)),
                ("triage_alert", triage_alert(cfg, data, result.series, alert["lots"], metric)),
            ):
                row[name] = found[0]["verdict"] == "suspect" and found[0]["cause"] == cause
        rows.append(row)
    return rows


def _false_alarm_rate(cfg: LineConfig, seed: int, by_part: bool) -> float:
    """Share of monitored measurements flagged on a line with no faults at all."""
    series = run(cfg, SyntheticSource(cfg, seed, faults=False).fetch(), by_part).series
    live = series[series["monitored"]]
    return float((live["rules"] != "").mean())


def evaluate(cfg: LineConfig, seeds: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    detail, overall = [], []
    for name, by_part in (("per part", True), ("pooled (naive)", False)):
        df = pd.DataFrame([r for s in range(seeds) for r in _one_seed(cfg, 1000 + s, by_part)])
        for cause, g in df.groupby("cause"):
            found = g[g["detected"]]
            detail.append({
                "limits": name, "fault": cause, "detected": g["detected"].mean(),
                "median_delay_lots": found["delay_lots"].median() if len(found) else None,
                **{c: found[c].astype(float).mean() if len(found) else None
                   for c in ("triage_first", "triage_alert")}})
        rates = [_false_alarm_rate(cfg, 1000 + s, by_part) for s in range(seeds)]
        overall.append({"limits": name, "detected": df["detected"].mean(),
                        "false_alarm_rate": sum(rates) / len(rates)})
    return pd.DataFrame(overall), pd.DataFrame(detail)
