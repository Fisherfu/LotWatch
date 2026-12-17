"""Data contract. Implement `DataSource` to connect anything other than the simulator."""

from dataclasses import dataclass
from typing import Protocol

import pandas as pd


@dataclass
class LineData:
    lots: pd.DataFrame          # lot_id, part, machine, material_lot, finished_at, qty
    measurements: pd.DataFrame  # lot_id, metric, value
    params: pd.DataFrame        # lot_id, param, value
    defects: pd.DataFrame       # lot_id, code, units
    materials: pd.DataFrame     # material_lot, value


class DataSource(Protocol):
    def fetch(self) -> LineData: ...
