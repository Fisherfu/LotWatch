"""Synthetic line with injected, labelled faults.

The labels are never passed to the engine. They exist only so `evaluate.py` can score it.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import LineConfig
from .source import LineData

NOISE = {"part_weight_g": 0.10, "wall_mm": 0.015, "coat_um": 0.60,
         "mold_temp_c": 1.0, "oven_temp_c": 1.0}
LOTS_PER_MATERIAL = 25


@dataclass(frozen=True)
class Fault:
    fault_id: str
    cause: str  # material | parameter | machine
    metric: str
    start: int
    stop: int
    size: float  # peak shift, in sigma of the metric
    # False: a decoy. The cause leaves its trace (a parameter step, an unusual material lot)
    # but the metric does not move and no lot is labelled.
    effect: bool = True
    # The trace: how far the parameter or the material property moves, in its own sigma.
    trace: float = 6.0


def plan_faults(n_lots: int, scale: float = 1.0, together: bool = False) -> list[Fault]:
    """One fault per cause, all after the period used to estimate limits.

    `scale` shrinks each fault's shift and its cause's trace by the same factor, as a smaller
    upset of the same process would. `together` starts all three at the same lot, so each is
    a simultaneous decoy for the others; by default they never overlap.
    """
    def at(x: float) -> int:
        return int(n_lots * x)

    first = at(0.50) // LOTS_PER_MATERIAL * LOTS_PER_MATERIAL
    starts = (first, first, first) if together else (first, at(0.65), at(0.80))
    trace = 6.0 * scale
    return [
        Fault("F1", "material", "part_weight_g", starts[0], starts[0] + LOTS_PER_MATERIAL,
              3.5 * scale, trace=trace),
        Fault("F2", "parameter", "wall_mm", starts[1], starts[1] + 45, 3.5 * scale,
              trace=trace),
        Fault("F3", "machine", "coat_um", starts[2], starts[2] + at(0.15), 5.0 * scale),
    ]


class SyntheticSource:
    def __init__(self, cfg: LineConfig, seed: int | None = None,
                 faults: bool | list[Fault] = True):
        """`faults`: True for the standard plan, False for none, or a list to inject."""
        self.cfg = cfg
        self.seed = cfg.seed if seed is None else seed
        if isinstance(faults, bool):
            faults = plan_faults(cfg.n_lots) if faults else []
        self.faults = list(faults)
        self.truth = pd.DataFrame(columns=["lot_id", "fault_id", "cause", "metric"])

    def fetch(self) -> LineData:
        cfg, rng, n = self.cfg, np.random.default_rng(self.seed), self.cfg.n_lots
        lot_ids = np.array([f"{cfg.code}-{i:05d}" for i in range(n)])
        part = rng.choice(list(cfg.parts), n)
        machine = rng.choice(cfg.machines, n)
        material_no = np.arange(n) // LOTS_PER_MATERIAL
        material = np.array([f"R{i:03d}" for i in material_no])
        index = rng.normal(0, 1, material_no.max() + 1)
        finished = pd.Timestamp("2026-01-01") + pd.to_timedelta(np.arange(n) * 2, unit="h")

        shift = {m: np.zeros(n) for m in NOISE}  # in sigma
        truth = []
        for f in self.faults:
            hit = np.zeros(n, bool)
            hit[f.start:f.stop] = True
            size = np.full(n, f.size)
            if f.cause == "machine":  # gradual wear on one machine
                hit &= machine == cfg.machines[1]
                size = f.size * np.clip((np.arange(n) - f.start) / (f.stop - f.start), 0, 1)
            elif f.cause == "material":
                index[material_no[f.start]] = f.trace
            elif f.cause == "parameter":
                param = cfg.station_of(f.metric).params[0]
                shift[param][hit] += f.trace
            if f.effect:
                shift[f.metric][hit] += size[hit]
                truth += [(lot, f.fault_id, f.cause, f.metric) for lot in lot_ids[hit]]
        self.truth = pd.DataFrame(truth, columns=self.truth.columns)

        def column(name: str, extra=0.0) -> np.ndarray:
            nominal = np.array([cfg.parts[p][name] for p in part])
            return nominal + NOISE[name] * (rng.normal(0, 1, n) + shift[name] + extra)

        measurements, params = [], []
        for station in cfg.stations:
            for name in station.metrics:
                measurements.append(pd.DataFrame(
                    {"lot_id": lot_ids, "metric": name, "value": column(name)}))
            for name in station.params:
                params.append(pd.DataFrame(
                    {"lot_id": lot_ids, "param": name, "value": column(name)}))

        qty = rng.integers(900, 1100, n)
        severity = sum(np.clip(np.abs(shift[m]) - 1, 0, None)
                       for s in cfg.stations for m in s.metrics)
        defects = []
        for j, code in enumerate(cfg.defect_codes):
            rate = 0.004 + (0.006 * severity if j == 0 else 0)
            defects.append(pd.DataFrame(
                {"lot_id": lot_ids, "code": code, "units": rng.binomial(qty, rate)}))

        return LineData(
            lots=pd.DataFrame({"lot_id": lot_ids, "part": part, "machine": machine,
                               "material_lot": material, "finished_at": finished, "qty": qty}),
            measurements=pd.concat(measurements, ignore_index=True),
            params=pd.concat(params, ignore_index=True),
            defects=pd.concat(defects, ignore_index=True),
            materials=pd.DataFrame({"material_lot": [f"R{i:03d}" for i in range(len(index))],
                                    "value": 12 + 0.3 * index}),
        )


# Candidate rules with a known answer, for `rules.py`. Each kind is (count, description).
RULE_KINDS = {
    "real": (8, "within-part relation, r about 0.3, in every part and month"),
    "reversed": (2, "real within-part relation, but parts push the pooled r the other way"),
    "weak": (4, "real but small, r about 0.07: significant with many lots, too weak to act on"),
    "part_only": (6, "no relation within parts; part offsets alone make a pooled r"),
    "one_month": (4, "strong relation in one month only"),
    "noise": (200, "no relation at all"),
}
USEFUL_KINDS = ("real", "reversed")


def rule_benchmark(seed: int, parts: int = 4, lots: int = 3000, days: int = 180
                   ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(lots with one x and one y column per candidate, truth per candidate).

    The truth gives each candidate's kind and the sign of its real within-part slope (0: none).

    The truth table is for scoring only; `rules.validate` must never see it.
    """
    rng = np.random.default_rng(seed)
    part = rng.integers(0, parts, lots)
    finished = pd.Timestamp("2026-01-01") + pd.to_timedelta(
        np.sort(rng.uniform(0, days, lots)), unit="D")
    month = finished.month.to_numpy()
    columns, truth = {}, []
    for kind, (count, _) in RULE_KINDS.items():
        for i in range(count):
            x_part, y_part = rng.normal(0, 1, parts), rng.normal(0, 1, parts)
            slope = 0.0
            if kind == "real":
                slope = 0.32 * rng.choice([-1, 1])
            elif kind == "reversed":
                slope = -0.32
                y_part = 2.0 * x_part  # parts align positively, the real slope is negative
            elif kind == "weak":
                slope = 0.07
            elif kind == "part_only":
                y_part = 2.0 * x_part
            x_within = rng.normal(0, 1, lots)
            effect = slope * x_within
            if kind == "one_month":
                effect = np.where(month == rng.integers(1, days // 30 + 1),
                                  1.5 * x_within, 0.0)
            # How much parts differ: part alone explains about 4% to 90% of the variance,
            # except where the kind is defined by large part differences.
            scale = 3.0 if kind in ("reversed", "part_only") else rng.uniform(0.2, 3.0)
            name = f"{kind}_{i}"
            columns[f"x_{name}"] = scale * x_part[part] + x_within
            columns[f"y_{name}"] = scale * y_part[part] + effect + rng.normal(0, 1, lots)
            truth.append((f"x_{name}", f"y_{name}", kind, int(np.sign(slope))))
    frame = pd.DataFrame({"part": [f"P{p}" for p in part], "finished_at": finished, **columns})
    return frame, pd.DataFrame(truth, columns=["x", "y", "kind", "sign"])
