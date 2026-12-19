"""Tools an investigator may call about one alert. They read only the data they are given.

`evaluate_cases` passes data cut off at the asked lot, so no tool can look ahead. Each tool
returns a small text table: models read it, and `agent.py` checks claims against it.
"""

import pandas as pd

from .cases import Case
from .config import LineConfig
from .source import LineData
from .spc import robust_limits

# Small local models have small context windows: keep every table short.
MAX_LOTS = 30


class ToolError(ValueError):
    """A bad call. The message goes back to the model so it can correct itself."""


def _table(df: pd.DataFrame) -> str:
    return df.to_csv(index=False, float_format="%.2f").strip() if len(df) else "(no rows)"


def _count(args: dict, name: str, default: int, top: int) -> int:
    try:
        n = int(args.get(name, default))
    except (TypeError, ValueError):
        raise ToolError(f"{name} must be a whole number") from None
    return max(1, min(n, top))


class Toolbox:
    def __init__(self, cfg: LineConfig, case: Case, data: LineData, series: pd.DataFrame):
        self.cfg, self.case, self.data = cfg, case, data
        self.station = cfg.station_of(case.metric)
        self.series = series[series["metric"] == case.metric].sort_values(
            ["finished_at", "lot_id"])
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
            fn("machine_comparison", f"Mean z of {self.case.metric} per machine over recent "
               "lots, and in their first and second halves.", {"lots": lots}),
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

    def metric_history(self, args: dict) -> str:
        df = self.series
        if args.get("part"):
            if args["part"] not in self.cfg.parts:
                raise ToolError(f"unknown part; use one of: {', '.join(self.cfg.parts)}")
            df = df[df["part"] == args["part"]]
        df = df.tail(_count(args, "lots", 20, MAX_LOTS))
        return _table(df[["lot_id", "part", "machine", "material_lot", "z", "rules"]]
                      .rename(columns={"rules": "rule"}))

    def parameter_history(self, args: dict) -> str:
        param = args.get("param")
        if param not in self.station.params:
            raise ToolError(f"param must be one of: {', '.join(self.station.params)}")
        values = self.data.params[self.data.params["param"] == param][["lot_id", "value"]]
        df = self.data.lots[["lot_id", "part", "finished_at"]].merge(values, on="lot_id")
        df = df.sort_values(["finished_at", "lot_id"])
        df["z"] = float("nan")
        for _, g in df.groupby("part"):
            limits = robust_limits(g["value"].head(self.cfg.baseline_lots))
            if limits is not None:
                df.loc[g.index, "z"] = limits.z(g["value"])
        return _table(df.tail(_count(args, "lots", 20, MAX_LOTS))[["lot_id", "part", "value", "z"]])

    def material_lots(self, args: dict) -> str:
        lots = self.data.lots.sort_values(["finished_at", "lot_id"])
        used = lots.groupby("material_lot", sort=False).agg(
            first_lot=("lot_id", "first"), lots_so_far=("lot_id", "size")).reset_index()
        prop = self.data.materials.set_index("material_lot")["value"]
        used["value"] = used["material_lot"].map(prop)
        mean_z = self.series.groupby("material_lot")["z"].mean()
        used[f"mean_z_{self.case.metric}"] = used["material_lot"].map(mean_z)
        used["z"] = float("nan")
        for i in range(len(used)):
            limits = robust_limits(used["value"].iloc[:i])  # earlier material lots only
            if i >= 5 and limits is not None:
                used.loc[used.index[i], "z"] = float(limits.z(used["value"].iloc[i]))
        cols = ["material_lot", "value", "z", "first_lot", "lots_so_far",
                f"mean_z_{self.case.metric}"]
        return _table(used.tail(_count(args, "count", 6, 12))[cols])

    def machine_comparison(self, args: dict) -> str:
        df = self.series.tail(_count(args, "lots", MAX_LOTS, MAX_LOTS)).reset_index(drop=True)
        half = len(df) // 2
        rows = []
        for machine, g in df.groupby("machine"):
            first, second = g[g.index < half]["z"], g[g.index >= half]["z"]
            rows.append({"machine": machine, "lots": len(g), "mean_z": g["z"].mean(),
                         "mean_z_first_half": first.mean() if len(first) else float("nan"),
                         "mean_z_second_half": second.mean() if len(second) else float("nan")})
        return _table(pd.DataFrame(rows))
