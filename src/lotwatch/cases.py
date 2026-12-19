"""Investigation cases with a known cause, for scoring triage and the investigation agent.

Each case is one SPC alert, asked about at one lot: "what is causing this?". The answer is one
of `ANSWERS`. Cases are regenerated from (line, seed, scenario), so no dataset is stored.

What an investigator may see is a `Case` plus the line's data up to `Case.lot_id`. The truth
and the scenario name are for `evaluate.py` only: the scenario name gives the answer away.
"""

import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .alerts import ingest
from .config import LineConfig
from .engine import Result, run
from .simulate import LOTS_PER_MATERIAL, Fault, SyntheticSource
from .source import LineData
from .store import Store

ANSWERS = ("material", "parameter", "machine", "none")

# name: (cases, cause, description)
SCENARIOS = {
    "material": (8, "material", "a bad material lot shifts part weight"),
    "parameter": (8, "parameter", "a mould temperature step shifts wall thickness"),
    "machine_early": (8, "machine", "wear on one machine, asked at its first flagged lot"),
    "machine_late": (8, "machine", "the same wear, asked at its eighth flagged lot"),
    # Decoys start 8 to 15 lots before the real cause and change nothing on their own.
    "material_with_decoy": (12, "material", "bad material lot; decoy mould temperature step"),
    "parameter_with_decoy": (12, "parameter", "mould temperature step; decoy material lot"),
    "none": (16, "none", "no fault: an alert from noise alone"),
}
LINES = ("DEMO-A", "DEMO-B")
FIRST_SEED = 3000
LATE_HIT = 8  # machine_late asks at this flagged lot, or the last one if there are fewer


@dataclass(frozen=True)
class Case:
    """What an investigator is given. No truth here."""

    case_id: str
    line: str
    metric: str
    part: str
    lot_id: str                   # the lot the question is asked at
    alert_lots: tuple[str, ...]   # lots of the alert so far, oldest first, ending at lot_id


@dataclass(frozen=True)
class Truth:
    case_id: str
    split: str      # dev: may be used to build and tune; test: final score only
    scenario: str
    cause: str
    seed: int


def _plan(scenario: str, cfg: LineConfig, rng: np.random.Generator) -> tuple[list[Fault], str]:
    """Faults to inject and the metric the alert is about."""
    n = cfg.n_lots
    start = int(rng.uniform(0.45, 0.70) * n)
    boundary = start // LOTS_PER_MATERIAL * LOTS_PER_MATERIAL
    lead = int(rng.integers(8, 16))
    if scenario == "material":
        return [Fault("F", "material", "part_weight_g", boundary,
                      boundary + LOTS_PER_MATERIAL, 3.5)], "part_weight_g"
    if scenario == "parameter":
        return [Fault("F", "parameter", "wall_mm", start, start + 45, 3.5)], "wall_mm"
    if scenario in ("machine_early", "machine_late"):
        return [Fault("F", "machine", "coat_um", start, start + int(0.15 * n), 5.0)], "coat_um"
    if scenario == "material_with_decoy":
        return [Fault("F", "material", "part_weight_g", boundary,
                      boundary + LOTS_PER_MATERIAL, 3.5),
                Fault("D", "parameter", "part_weight_g", boundary - lead,
                      boundary - lead + 45, 0.0, effect=False)], "part_weight_g"
    if scenario == "parameter_with_decoy":
        return [Fault("F", "parameter", "wall_mm", boundary + lead, boundary + lead + 45, 3.5),
                Fault("D", "material", "wall_mm", boundary,
                      boundary + LOTS_PER_MATERIAL, 0.0, effect=False)], "wall_mm"
    if scenario == "none":
        return [], ""
    raise KeyError(scenario)


def _alert_lots(cfg: LineConfig, events: pd.DataFrame, lot: pd.Series, metric: str
                ) -> tuple[str, ...]:
    """The alert containing `lot`, grouped exactly as production does, from events up to it."""
    seen = events[events["finished_at"] <= lot["finished_at"]]
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(Path(tmp) / "case.sqlite")
        ingest(cfg, store, seen)
        alerts = store.alerts()
    match = next(a for a in alerts
                 if a["subject"] == metric and a["part"] == lot["part"]
                 and lot["lot_id"] in a["lots"])
    return tuple(match["lots"])


def _try(cfg: LineConfig, scenario: str, seed: int, case_id: str
         ) -> tuple[Case, LineData, Result] | None:
    rng = np.random.default_rng(seed)
    faults, metric = _plan(scenario, cfg, rng)
    source = SyntheticSource(cfg, seed, faults)
    data = source.fetch()
    result = run(cfg, data)
    events = result.events[result.events["kind"] == "spc"]
    if scenario == "none":
        if events.empty:
            return None
        hit = events.iloc[int(rng.integers(len(events)))]
        metric = hit["subject"]
    else:
        hits = events[(events["subject"] == metric)
                      & events["lot_id"].isin(source.truth["lot_id"])]
        if hits.empty:
            return None
        k = min(LATE_HIT, len(hits)) - 1 if scenario == "machine_late" else 0
        hit = hits.iloc[k]
    lot = data.lots.set_index("lot_id").loc[hit["lot_id"]]
    lot["lot_id"] = hit["lot_id"]
    case = Case(case_id, cfg.code, metric, lot["part"], hit["lot_id"],
                _alert_lots(cfg, events, lot, metric))
    return case, data, result


def build(lines: dict[str, LineConfig], scenario: str, index: int, seed: int
          ) -> tuple[Case, Truth, LineData, Result]:
    """One case. If the alert never fires for this seed, the next seed is tried."""
    cfg = lines[LINES[index % len(LINES)]]
    case_id = f"{scenario}-{index:02d}"
    for attempt in range(20):
        found = _try(cfg, scenario, seed + 100_000 * attempt, case_id)
        if found:
            case, data, result = found
            split = "dev" if index % 3 == 0 else "test"
            truth = Truth(case_id, split, scenario, SCENARIOS[scenario][1],
                          seed + 100_000 * attempt)
            return case, truth, data, result
    raise RuntimeError(f"{case_id}: no alert in 20 seeds")


def all_cases(lines: dict[str, LineConfig]):
    """Yield (Case, Truth, LineData, Result) for every case, in a fixed order."""
    seed = FIRST_SEED
    for scenario, (count, _, _) in SCENARIOS.items():
        for index in range(count):
            yield build(lines, scenario, index, seed)
            seed += 1


def as_of(data: LineData, lot_id: str) -> LineData:
    """The line's data as it stood when `lot_id` finished: nothing later."""
    t = data.lots.set_index("lot_id").loc[lot_id, "finished_at"]
    lots = data.lots[data.lots["finished_at"] <= t]
    keep = set(lots["lot_id"])
    return LineData(
        lots=lots.reset_index(drop=True),
        measurements=data.measurements[data.measurements["lot_id"].isin(keep)],
        params=data.params[data.params["lot_id"].isin(keep)],
        defects=data.defects[data.defects["lot_id"].isin(keep)],
        materials=data.materials[data.materials["material_lot"].isin(lots["material_lot"])],
    )


def find(lines: dict[str, LineConfig], case_id: str):
    """(Case, Truth, data up to the asked lot, scored series up to it) for one case id."""
    scenario, _, index = case_id.rpartition("-")
    if scenario not in SCENARIOS or not index.isdigit():
        raise KeyError(f"unknown case {case_id!r}")
    seed = FIRST_SEED
    for name, (count, _, _) in SCENARIOS.items():
        if name == scenario:
            if int(index) >= count:
                raise KeyError(f"unknown case {case_id!r}")
            case, truth, data, result = build(lines, scenario, int(index), seed + int(index))
            seen = as_of(data, case.lot_id)
            return case, truth, seen, result.series[
                result.series["lot_id"].isin(seen.lots["lot_id"])]
        seed += count
    raise KeyError(case_id)
