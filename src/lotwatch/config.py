"""Everything that differs between production lines lives in a TOML file."""

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Station:
    code: str
    metrics: tuple[str, ...]
    params: tuple[str, ...] = ()
    uses_material: bool = False


@dataclass(frozen=True)
class LineConfig:
    code: str
    stations: tuple[Station, ...]
    parts: dict[str, dict[str, float]]
    machines: tuple[str, ...]
    defect_codes: tuple[str, ...]
    material_name: str
    material_property: str
    baseline_lots: int = 60
    nelson_rules: tuple[int, ...] = (1, 2, 5)
    cooldown_hours: float = 48
    sbl_min_units: int = 5
    n_lots: int = 900
    seed: int = 0

    def station_of(self, metric: str) -> Station:
        for station in self.stations:
            if metric in station.metrics:
                return station
        raise KeyError(f"unknown metric: {metric}")


def load_line(path: str | Path) -> LineConfig:
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    material = raw.pop("material")
    stations = tuple(
        Station(s["code"], tuple(s["metrics"]), tuple(s.get("params", ())),
                s.get("uses_material", False))
        for s in raw.pop("stations")
    )
    for key in ("machines", "defect_codes", "nelson_rules"):
        if key in raw:
            raw[key] = tuple(raw[key])
    cfg = LineConfig(stations=stations, material_name=material["name"],
                     material_property=material["property"], **raw)
    if cfg.baseline_lots < 20:
        raise ValueError("baseline_lots must be at least 20")
    return cfg


def load_lines(folder: str | Path) -> dict[str, LineConfig]:
    lines = [load_line(p) for p in sorted(Path(folder).glob("*.toml"))]
    if not lines:
        raise FileNotFoundError(f"no line configs in {folder}")
    if len({c.code for c in lines}) != len(lines):
        raise ValueError("duplicate line code")
    return {c.code: c for c in lines}
