"""First-pass triage for an SPC alert: which cause does the evidence point to?

This ranks where to look first. It is association, not proof of cause.
"""

from collections import Counter
from dataclasses import asdict, dataclass

import pandas as pd

from .config import LineConfig
from .source import LineData
from .spc import robust_limits

MIN_COMPARABLE = 5


@dataclass
class Finding:
    cause: str    # parameter | material | machine
    verdict: str  # suspect | unlikely | insufficient
    score: float
    evidence: str


def triage(cfg: LineConfig, data: LineData, series: pd.DataFrame, lot_id: str,
           metric: str) -> list[dict]:
    lot = data.lots.set_index("lot_id").loc[lot_id]
    station = cfg.station_of(metric)
    past = data.lots[data.lots["finished_at"] < lot["finished_at"]]  # no look-ahead
    findings = []

    # Parameters depend on the part's recipe, so compare within the same part only.
    same_part = set(past.loc[past["part"] == lot["part"], "lot_id"].head(cfg.baseline_lots))
    for param in station.params:
        values = data.params[data.params["param"] == param].set_index("lot_id")["value"]
        limits = robust_limits(values[values.index.isin(same_part)])
        if len(same_part) < MIN_COMPARABLE or limits is None or lot_id not in values.index:
            findings.append(Finding("parameter", "insufficient", 0, f"{param}: too little history"))
            continue
        z = float(limits.z(values[lot_id]))
        findings.append(Finding("parameter", "suspect" if abs(z) > 3 else "unlikely", abs(z),
                                f"{param} is {z:+.1f} sigma from the same part's baseline"))

    if station.uses_material:
        values = data.materials.set_index("material_lot")["value"]
        earlier = [m for m in past["material_lot"].unique() if m != lot["material_lot"]]
        limits = robust_limits(values.reindex(earlier).dropna())
        if len(earlier) < MIN_COMPARABLE or limits is None or lot["material_lot"] not in values:
            findings.append(Finding("material", "insufficient", 0, "too few earlier material lots"))
        else:
            z = float(limits.z(values[lot["material_lot"]]))
            findings.append(Finding(
                "material", "suspect" if abs(z) > 3 else "unlikely", abs(z),
                f"{cfg.material_name} {lot['material_lot']} {cfg.material_property} is "
                f"{z:+.1f} sigma from earlier lots"))

    # Is the shift confined to this machine? Compare recent z scores across machines.
    recent = series[(series["metric"] == metric) & series["monitored"]
                    & (series["finished_at"] <= lot["finished_at"])].tail(45)
    mine = recent.loc[recent["machine"] == lot["machine"], "z"]
    others = recent.loc[recent["machine"] != lot["machine"], "z"]
    if min(len(mine), len(others)) < MIN_COMPARABLE:
        findings.append(Finding("machine", "insufficient", 0, "too few recent lots to compare"))
    else:
        gap = float(mine.mean() - others.mean())
        score = abs(gap) / (1 / len(mine) + 1 / len(others)) ** 0.5
        findings.append(Finding("machine", "suspect" if score > 3 else "unlikely", score,
                                f"{lot['machine']} runs {gap:+.1f} sigma vs other machines"))

    findings.sort(key=lambda f: (f.verdict != "suspect", -f.score))
    return [asdict(f) for f in findings]


def triage_alert(cfg: LineConfig, data: LineData, series: pd.DataFrame, lots: list[str],
                 metric: str) -> list[dict]:
    """Triage every lot in an alert and report the latest lot backing the majority suspect.

    One lot is not enough: early lots of a slow drift show no cause yet, and a stray
    late lot must not overwrite a good conclusion.
    """
    results = [triage(cfg, data, series, lot, metric) for lot in lots]
    votes = Counter(r[0]["cause"] for r in results if r[0]["verdict"] == "suspect")
    if not votes:
        return results[-1]
    winner = votes.most_common(1)[0][0]
    return next(r for r in reversed(results)
                if r[0]["verdict"] == "suspect" and r[0]["cause"] == winner)
