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
CAUSES = ANSWERS[:3]


def is_answer(answer: str) -> bool:
    """One of `ANSWERS`, or "can't tell": two or more causes, sorted and joined by "|", when
    the data cannot tell them apart (e.g. "material|parameter")."""
    parts = answer.split("|")
    return answer in ANSWERS or (len(parts) > 1 and set(parts) <= set(CAUSES)
                                 and parts == sorted(set(parts)))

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
# Harder scenarios, for the "hard" set only: smaller faults (shift and trace shrunk together,
# as in `simulate.plan_faults`) and decoys that start on the same lot as the real cause.
HARD_SCENARIOS = {
    "material_small": (8, "material", "bad material lot at half size: 1.75 sigma, trace 3"),
    "parameter_small": (8, "parameter", "temperature step at half size: 1.75 sigma, trace 3"),
    "material_smaller": (8, "material", "bad material lot at 0.35: 1.2 sigma, trace 2.1"),
    "parameter_smaller": (8, "parameter", "temperature step at 0.35: 1.2 sigma, trace 2.1"),
    "machine_small": (8, "machine", "wear at half size, asked at its first flagged lot"),
    "material_with_simultaneous_decoy": (12, "material",
                                         "bad material lot; decoy step on the same lot"),
    "parameter_with_simultaneous_decoy": (12, "parameter",
                                          "temperature step; decoy material lot on the same lot"),
    "none": (16, "none", "no fault: an alert from noise alone"),
}
ALL_SCENARIOS = {**SCENARIOS, **HARD_SCENARIOS}
LINES = ("DEMO-A", "DEMO-B")
FIRST_SEED = 3000
# More sets of the same scenarios, from seeds nothing was built or tuned on. Every case in them is
# held out (split: the set's name). "fresh" scored causal triage. "final" was added afterwards to
# score the two-stage investigator, whose design was chosen after seeing answers on the first two
# sets. Build retries add 100000 per attempt, so the sets never overlap.
# "hard" has its own scenarios (`HARD_SCENARIOS`); nothing was tuned on it either.
# name: (first seed, case id prefix)
# "hard2" repeats "hard" from new seeds: "can't tell" answers were added after seeing "hard".
# "final2" and "hard3" score causal triage version 2, built on the original build cases and on
# "hard".
CASE_SETS = {"original": (FIRST_SEED, ""), "fresh": (5000, "fresh/"), "final": (7000, "final/"),
             "hard": (9000, "hard/"), "hard2": (11000, "hard2/"), "final2": (13000, "final2/"),
             "hard3": (15000, "hard3/")}


def scenarios_of(case_set: str) -> dict[str, tuple[int, str, str]]:
    return HARD_SCENARIOS if case_set.startswith("hard") else SCENARIOS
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
    scale = 0.5 if scenario.endswith("_small") else 0.35 if scenario.endswith("_smaller") else 1
    if scenario.startswith("material_small"):
        return [Fault("F", "material", "part_weight_g", boundary,
                      boundary + LOTS_PER_MATERIAL, 3.5 * scale, trace=6.0 * scale)
                ], "part_weight_g"
    if scenario.startswith("parameter_small"):
        return [Fault("F", "parameter", "wall_mm", start, start + 45, 3.5 * scale,
                      trace=6.0 * scale)], "wall_mm"
    if scenario == "machine_small":
        return [Fault("F", "machine", "coat_um", start, start + int(0.15 * n), 5.0 * scale)
                ], "coat_um"
    if scenario.endswith("_with_simultaneous_decoy"):
        lead = 0
        scenario = scenario.replace("simultaneous_", "")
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


def _try(cfg: LineConfig, scenario: str, seed: int, case_id: str, hit: int | None = None
         ) -> tuple[Case, LineData, Result, int] | None:
    """(case, data, result, which flagged lot the question is asked at). `hit` asks a fault
    case at that flagged lot of the fault, or the last one if there are fewer."""
    rng = np.random.default_rng(seed)
    faults, metric = _plan(scenario, cfg, rng)
    source = SyntheticSource(cfg, seed, faults)
    data = source.fetch()
    result = run(cfg, data)
    events = result.events[result.events["kind"] == "spc"]
    if scenario == "none":
        if events.empty:
            return None
        asked = int(rng.integers(len(events)))
        hit = events.iloc[asked]
        metric = hit["subject"]
    else:
        hits = events[(events["subject"] == metric)
                      & events["lot_id"].isin(source.truth["lot_id"])]
        if hits.empty:
            return None
        k = min(LATE_HIT, len(hits)) - 1 if scenario == "machine_late" else 0
        if hit is not None:
            k = min(hit, len(hits)) - 1
        asked = k
        hit = hits.iloc[k]
    lot = data.lots.set_index("lot_id").loc[hit["lot_id"]]
    lot["lot_id"] = hit["lot_id"]
    case = Case(case_id, cfg.code, metric, lot["part"], hit["lot_id"],
                _alert_lots(cfg, events, lot, metric))
    return case, data, result, asked + 1


def build(lines: dict[str, LineConfig], scenario: str, index: int, seed: int,
          case_set: str = "original") -> tuple[Case, Truth, LineData, Result]:
    """One case. If the alert never fires for this seed, the next seed is tried."""
    return _build(lines, scenario, index, seed, case_set)[:4]


def _build(lines: dict[str, LineConfig], scenario: str, index: int, seed: int,
           case_set: str = "original", hit: int | None = None
           ) -> tuple[Case, Truth, LineData, Result, int]:
    """`build`, plus which flagged lot it is asked at. `hit`: see `asked_later`."""
    cfg = lines[LINES[index % len(LINES)]]
    case_id = f"{CASE_SETS[case_set][1]}{scenario}-{index:02d}"
    if hit is not None:
        case_id += f"@{hit}"
    for attempt in range(20):
        found = _try(cfg, scenario, seed + 100_000 * attempt, case_id, hit)
        if found:
            case, data, result, asked = found
            split = (case_set if case_set != "original"
                     else "dev" if index % 3 == 0 else "test")
            truth = Truth(case_id, split, scenario, ALL_SCENARIOS[scenario][1],
                          seed + 100_000 * attempt)
            return case, truth, data, result, asked
    raise RuntimeError(f"{case_id}: no alert in 20 seeds")


def all_cases(lines: dict[str, LineConfig], case_set: str = "original"):
    """Yield (Case, Truth, LineData, Result) for every case of one of `CASE_SETS`, in a fixed
    order."""
    seed = CASE_SETS[case_set][0]
    for scenario, (count, _, _) in scenarios_of(case_set).items():
        for index in range(count):
            yield build(lines, scenario, index, seed, case_set)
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
    case_set = next((name for name, (_, prefix) in CASE_SETS.items()
                     if prefix and case_id.startswith(prefix)), "original")
    seed, prefix = CASE_SETS[case_set]
    scenario, _, index = case_id.removeprefix(prefix).rpartition("-")
    if scenario not in scenarios_of(case_set) or not index.isdigit():
        raise KeyError(f"unknown case {case_id!r}")
    for name, (count, _, _) in scenarios_of(case_set).items():
        if name == scenario:
            if int(index) >= count:
                raise KeyError(f"unknown case {case_id!r}")
            case, truth, data, result = build(lines, scenario, int(index), seed + int(index),
                                              case_set)
            seen = as_of(data, case.lot_id)
            return case, truth, seen, result.series[
                result.series["lot_id"].isin(seen.lots["lot_id"])]
        seed += count
    raise KeyError(case_id)


LATER = (1, 3, 5, 8)
# Every fault scenario but machine_late, which is machine_early asked later.
LATER_SCENARIOS = tuple(name for name, (_, cause, _) in ALL_SCENARIOS.items()
                        if cause != "none" and name != "machine_late")


def asked_later(lines: dict[str, LineConfig], hits=LATER, case_set: str = "original"):
    """Every fault case asked again at its 1st, 3rd, 5th and 8th flagged lot: more lots carry
    the cause each time, so investigators have more evidence. Yields (Case, Truth, LineData,
    Result, flagged lot asked at); a fault with fewer flagged lots is asked at its last one.
    machine_early stands for both machine scenarios: they differ only in when they are asked."""
    seed = CASE_SETS[case_set][0]
    for scenario, (count, _, _) in scenarios_of(case_set).items():
        for index in range(count):
            if scenario in LATER_SCENARIOS:
                for k in hits:
                    yield _build(lines, scenario, index, seed, case_set, k)
            seed += 1
