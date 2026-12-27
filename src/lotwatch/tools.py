"""Tools an investigator may call about one alert. They read only the data they are given.

`evaluate_cases` passes data cut off at the asked lot, so no tool can look ahead. Each tool
returns a one-line summary and then a small text table. The summary does the arithmetic a small
model gets wrong (how far off the asked lot is, how many lots ago a change started); the model
still has to weigh the candidates. Every number in a summary is also kept in `Toolbox.facts`,
so `agent.py` can check what the model says it read.
"""

import pandas as pd

from .cases import Case
from .config import LineConfig
from .source import LineData
from .spc import robust_limits

# Small local models have small context windows: keep every table short.
MAX_LOTS = 30
OFF = 3.0  # |z| beyond this counts as unusual in the summaries


class ToolError(ValueError):
    """A bad call. The message goes back to the model so it can correct itself."""


def _table(df: pd.DataFrame) -> str:
    return df.to_csv(index=False, float_format="%.2f").strip() if len(df) else "(no rows)"


def _z(x: float) -> str:
    return "n/a" if pd.isna(x) else f"{x:+.2f}"


def _count(args: dict, name: str, default: int, top: int) -> int:
    try:
        n = int(args.get(name, default))
    except (TypeError, ValueError):
        raise ToolError(f"{name} must be a whole number") from None
    return max(1, min(n, top))


def parameter_z(cfg: LineConfig, data: LineData, param: str) -> pd.DataFrame:
    """Every lot's value of one parameter, oldest first, with z from its part's first
    `baseline_lots` lots. Shared by the tools and `causal.py`, so both see the same numbers."""
    values = data.params[data.params["param"] == param][["lot_id", "value"]]
    df = data.lots[["lot_id", "part", "finished_at"]].merge(values, on="lot_id")
    df = df.sort_values(["finished_at", "lot_id"])
    df["z"] = float("nan")
    for _, g in df.groupby("part"):
        limits = robust_limits(g["value"].head(cfg.baseline_lots))
        if limits is not None:
            df.loc[g.index, "z"] = limits.z(g["value"])
    return df


def material_z(data: LineData) -> pd.DataFrame:
    """Material lots in order of first use, with the property's z against earlier material
    lots only (from the sixth on; NaN before)."""
    lots = data.lots.sort_values(["finished_at", "lot_id"])
    used = lots.groupby("material_lot", sort=False).agg(
        first_lot=("lot_id", "first"), lots_so_far=("lot_id", "size")).reset_index()
    used["value"] = used["material_lot"].map(data.materials.set_index("material_lot")["value"])
    used["z"] = float("nan")
    for i in range(len(used)):
        limits = robust_limits(used["value"].iloc[:i])  # earlier material lots only
        if i >= 5 and limits is not None:
            used.loc[used.index[i], "z"] = float(limits.z(used["value"].iloc[i]))
    return used


class Toolbox:
    def __init__(self, cfg: LineConfig, case: Case, data: LineData, series: pd.DataFrame):
        self.cfg, self.case, self.data = cfg, case, data
        self.station = cfg.station_of(case.metric)
        self.series = series[series["metric"] == case.metric].sort_values(
            ["finished_at", "lot_id"])
        order = data.lots.sort_values(["finished_at", "lot_id"])["lot_id"]
        self.position = {lot: i for i, lot in enumerate(order)}
        self.facts: dict[str, set] = {}  # every value a summary has shown, by key
        self.tools = {"metric_history": self.metric_history,
                      "parameter_history": self.parameter_history,
                      "machine_comparison": self.machine_comparison}
        if self.station.uses_material:
            self.tools["material_lots"] = self.material_lots

    def describe(self) -> str:
        c, s = self.case, self.station
        row = self.series[self.series["lot_id"] == c.lot_id].iloc[0]
        latest = (f"Latest lot {c.lot_id} is {row['z']:+.1f} sigma from the part's baseline "
                  f"(Nelson rule {row['rules']}).")
        lines = [
            f"Alert on line {c.line}, station {s.code}: metric {c.metric} on part {c.part}.",
            latest,
            f"Lots in this alert so far: {', '.join(c.alert_lots)}.",
            f"Process parameters at this station: {', '.join(s.params) or 'none'}.",
            f"Machines on the line: {', '.join(self.cfg.machines)}.",
        ]
        if s.uses_material:
            lines.append(f"This station uses {self.cfg.material_name}; each material lot has a "
                         f"measured {self.cfg.material_property}.")
        return "\n".join(lines)

    def schemas(self) -> list[dict]:
        def fn(name: str, text: str, props: dict, required=()) -> dict:
            return {"type": "function", "function": {
                "name": name, "description": text,
                "parameters": {"type": "object", "properties": props,
                               "required": list(required)}}}
        lots = {"type": "integer", "description": f"how many recent lots, 1 to {MAX_LOTS}"}
        out = [
            fn("metric_history", f"Recent lots of {self.case.metric}, all parts, oldest first: "
               "z (sigma from each part's own baseline), machine, material lot, rule broken.",
               {"lots": lots, "part": {"type": "string", "description": "only this part"}}),
            fn("parameter_history", "Recent lots of one process parameter, oldest first, with z "
               "from each part's own baseline.",
               {"param": {"type": "string", "enum": list(self.station.params)}, "lots": lots},
               ["param"]),
            fn("machine_comparison", f"Mean z of {self.case.metric} per machine over the last "
               f"{MAX_LOTS} lots, and in their first and second halves.", {}),
        ]
        if self.station.uses_material:
            out.append(fn(
                "material_lots", f"Recent material lots: {self.cfg.material_property}, its z "
                "against earlier material lots, first lot that used it, lots so far, and the "
                f"mean z of {self.case.metric} on those lots.",
                {"count": {"type": "integer", "description": "how many, 1 to 12"}}))
        return out

    def call(self, name: str, args: dict | None) -> str:
        if name not in self.tools:
            raise ToolError(f"unknown tool {name!r}; use one of: {', '.join(self.tools)}")
        if args is not None and not isinstance(args, dict):
            raise ToolError("arguments must be an object")
        return self.tools[name](args or {})

    def _ago(self, lot_id: str) -> int:
        """How many lots (all parts) finished between `lot_id` and the asked lot."""
        return self.position[self.case.lot_id] - self.position[lot_id]

    def _fact(self, key: str, value) -> None:
        if value is not None and not pd.isna(value):
            self.facts.setdefault(key, set()).add(
                round(float(value), 2) if isinstance(value, float) else value)

    def metric_history(self, args: dict) -> str:
        df = self.series
        if args.get("part"):
            if args["part"] not in self.cfg.parts:
                raise ToolError(f"unknown part; use one of: {', '.join(self.cfg.parts)}")
            df = df[df["part"] == args["part"]]
        df = df.tail(_count(args, "lots", 20, MAX_LOTS))
        off = df[df["z"].abs() > OFF]
        summary = f"Summary: {len(off)} of the {len(df)} lots shown are beyond +-{OFF:g} sigma."
        if len(off):
            ago = self._ago(off["lot_id"].iloc[0])
            summary += (f" The first of them, {off['lot_id'].iloc[0]}, finished {ago} lots "
                        "before the asked lot.")
            self._fact("metric.started_lots_ago", ago)
        return summary + "\n" + _table(
            df[["lot_id", "part", "machine", "material_lot", "z", "rules"]]
            .rename(columns={"rules": "rule"}))

    def parameter_history(self, args: dict) -> str:
        param = args.get("param")
        if param not in self.station.params:
            raise ToolError(f"param must be one of: {', '.join(self.station.params)}")
        df = parameter_z(self.cfg, self.data, param)
        # The change is the run of unusual lots that ends at the asked lot, over all history.
        z = df["z"].abs().to_numpy()
        run = 0
        while run < len(z) and z[len(z) - 1 - run] > OFF:
            run += 1
        asked = df["z"].iloc[-1]
        self._fact(f"parameter.{param}.asked_lot_z", asked)
        summary = f"Summary: at the asked lot {param} is {_z(asked)} sigma"
        if run:
            ago = self._ago(df["lot_id"].iloc[len(z) - run])
            self._fact(f"parameter.{param}.started_lots_ago", ago)
            summary += (f", beyond +-{OFF:g}. It has been beyond +-{OFF:g} on every lot since "
                        f"{df['lot_id'].iloc[len(z) - run]}, {ago} lots before the asked lot.")
        else:
            summary += f", within +-{OFF:g}."
        return summary + "\n" + _table(
            df.tail(_count(args, "lots", 20, MAX_LOTS))[["lot_id", "part", "value", "z"]])

    def material_lots(self, args: dict) -> str:
        mean_z = self.series.groupby("material_lot")["z"].mean()
        # Name both z columns for what they measure: small models mixed them up.
        prop_z, metric_z = f"{self.cfg.material_property}_z", f"{self.case.metric}_mean_z"
        used = material_z(self.data).rename(columns={"z": prop_z})
        used[metric_z] = used["material_lot"].map(mean_z)
        cols = ["material_lot", "value", prop_z, "first_lot", "lots_so_far", metric_z]
        mine = used.set_index("material_lot").loc[
            self.data.lots.set_index("lot_id").loc[self.case.lot_id, "material_lot"]]
        ago = self._ago(mine["first_lot"])
        self._fact("material.asked_lot_property_z", mine[prop_z])
        self._fact("material.started_lots_ago", ago)
        summary = (f"Summary: the asked lot used material lot {mine.name}. Its "
                   f"{self.cfg.material_property} is {_z(mine[prop_z])} sigma from earlier "
                   f"material lots (a property of the material, not of {self.case.metric}). "
                   f"It was first used at {mine['first_lot']}, {ago} lots before the asked lot.")
        return summary + "\n" + _table(used.tail(_count(args, "count", 6, 12))[cols])

    def machine_comparison(self, args: dict) -> str:
        # Always the full window: with fewer lots a machine may have none in a half.
        df = self.series.tail(MAX_LOTS).reset_index(drop=True)
        half = len(df) // 2

        def by_machine(d: pd.DataFrame) -> pd.DataFrame:
            rows = []
            for machine, g in d.groupby("machine"):
                first, second = g[g.index < half]["z"], g[g.index >= half]["z"]
                rows.append({"machine": machine, "lots": len(g), "mean_z": g["z"].mean(),
                             "mean_z_first_half": first.mean() if len(first) else float("nan"),
                             "mean_z_second_half": second.mean() if len(second) else float("nan")})
            return pd.DataFrame(rows).set_index("machine")

        table = by_machine(df)
        # The gap leaves the asked lot out: an alert lot would otherwise lift its own machine.
        rest = by_machine(df[df["lot_id"] != self.case.lot_id])
        mine = self.data.lots.set_index("lot_id").loc[self.case.lot_id, "machine"]
        gap = (rest.loc[mine, "mean_z_second_half"]
               - rest.drop(index=mine)["mean_z_second_half"].mean())
        self._fact("machine.asked_lot_machine", mine)
        self._fact("machine.gap", gap)
        summary = (f"Summary: the asked lot ran on {mine}. gap = {_z(gap)} sigma: mean z on "
                   f"{mine} minus the other machines over the last {half} lots, leaving the "
                   "asked lot out.")
        return summary + "\n" + _table(table.reset_index())


# The decision rules the agent's prompt states, as code. `tool_rules` applies them to the tools'
# own numbers, as a baseline with the same tools and rules but no language model; the agent's
# rule check applies them to the numbers the model wrote in its check form.
NEAR = 5    # lots: "about the same lot as the metric moved"
GAP = 1.0   # sigma: a machine's gap must be over this


def _num(x) -> float | None:
    try:
        return None if x is None else float(x)
    except (TypeError, ValueError):
        return None


def assess(checks: dict) -> dict[str, str | None]:
    """For each candidate cause in a check form: None if it fits the rules, else why not."""
    metric_ago = _num(checks.get("metric_started_lots_ago")) or 0.0

    def timed(what: str, z, ago) -> str | None:
        z, ago = _num(z), _num(ago)
        if z is None or abs(z) <= OFF:
            return f"{what} is not beyond +-{OFF:g} sigma at the asked lot"
        if ago is None or abs(ago - metric_ago) > NEAR:
            return (f"{what} started {ago:g} lots ago but the metric moved {metric_ago:g} lots "
                    f"ago, more than {NEAR} lots apart" if ago is not None
                    else f"{what} has no start lot")
        return None

    params = checks.get("parameters") if isinstance(checks.get("parameters"), dict) else {}
    why = [timed(name, p.get("asked_lot_z"), p.get("started_lots_ago"))
           for name, p in params.items() if isinstance(p, dict)]
    out = {"parameter": None if None in why else "; ".join(why) or "no parameter was checked"}
    if isinstance(checks.get("material"), dict):
        m = checks["material"]
        out["material"] = timed("the material lot", m.get("asked_lot_property_z"),
                                m.get("started_lots_ago"))
    machine = checks.get("machine") if isinstance(checks.get("machine"), dict) else {}
    gap = _num(machine.get("gap"))
    out["machine"] = (None if gap is not None and gap > GAP
                      else f"the machine gap is not over +{GAP:g} sigma")
    return out


def tool_rules(cfg: LineConfig, case: Case, data: LineData, series: pd.DataFrame) -> str:
    """Baseline investigator: call every tool, fill the check form from the summaries, apply
    `assess`. A parameter or material lot whose start is closest to the metric's wins; a machine
    only if neither fits. Equally close starts cannot be told apart: both are answered."""
    box = Toolbox(cfg, case, data, series)
    box.call("metric_history", {})
    for p in box.station.params:
        box.call("parameter_history", {"param": p})
    box.call("machine_comparison", {})
    if "material_lots" in box.tools:
        box.call("material_lots", {})

    def fact(key: str):
        values = box.facts.get(key)
        return next(iter(values)) if values else None

    checks = {"metric_started_lots_ago": fact("metric.started_lots_ago"),
              "parameters": {p: {k: fact(f"parameter.{p}.{k}")
                                 for k in ("asked_lot_z", "started_lots_ago")}
                             for p in box.station.params},
              "machine": {"gap": fact("machine.gap")}}
    if "material_lots" in box.tools:
        checks["material"] = {k: fact(f"material.{k}")
                              for k in ("asked_lot_property_z", "started_lots_ago")}
    return decide(checks)


def start_gaps(checks: dict) -> dict[str, float]:
    """For each parameter or material lot cause that fits the rules: how many lots its start is
    from the metric's (for "parameter", the closest of the parameters that fit)."""
    verdict = assess(checks)
    metric_ago = _num(checks.get("metric_started_lots_ago")) or 0.0
    gaps = {}
    if verdict["parameter"] is None:
        params = checks["parameters"].values()
        starts = [abs(_num(p.get("started_lots_ago")) - metric_ago) for p in params
                  if isinstance(p, dict) and abs(_num(p.get("asked_lot_z")) or 0) > OFF
                  and _num(p.get("started_lots_ago")) is not None]
        gaps["parameter"] = min(gap for gap in starts if gap <= NEAR)
    if "material" in verdict and verdict["material"] is None:
        gaps["material"] = abs(_num(checks["material"].get("started_lots_ago")) - metric_ago)
    return gaps


def decide(checks: dict) -> str:
    """The stated rules on a check form. A parameter or material lot whose start is closest to
    the metric's wins; equally close starts cannot be told apart, so both are answered; a
    machine only if neither fits."""
    gaps = start_gaps(checks)
    if gaps:
        best = min(gaps.values())
        return "|".join(sorted(c for c, gap in gaps.items() if gap == best))
    return "machine" if assess(checks)["machine"] is None else "none"
