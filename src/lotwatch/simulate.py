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


def plan_faults(n_lots: int) -> list[Fault]:
    """One fault per cause, all after the period used to estimate limits."""
    def at(x: float) -> int:
        return int(n_lots * x)

    first = at(0.50) // LOTS_PER_MATERIAL * LOTS_PER_MATERIAL
    return [
        Fault("F1", "material", "part_weight_g", first, first + LOTS_PER_MATERIAL, 3.5),
        Fault("F2", "parameter", "wall_mm", at(0.65), at(0.65) + 45, 3.5),
        Fault("F3", "machine", "coat_um", at(0.80), at(0.95), 5.0),
    ]


class SyntheticSource:
    def __init__(self, cfg: LineConfig, seed: int | None = None, faults: bool = True):
        self.cfg = cfg
        self.seed = cfg.seed if seed is None else seed
        self.faults = plan_faults(cfg.n_lots) if faults else []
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
                index[material_no[f.start]] = 6.0
            elif f.cause == "parameter":
                param = cfg.station_of(f.metric).params[0]
                shift[param][hit] += 6.0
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
