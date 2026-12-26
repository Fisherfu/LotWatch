"""Causal triage: which candidate cause explains the metric when the others are held fixed?

`triage.py` asks whether each candidate looks unusual at the asked lot. That is association,
and a decoy that is unusual at the same time looks just as guilty. Here each candidate gets an
exposure per lot over a recent window, and one regression estimates all their effects on the
metric together (segmented regression, as in an interrupted time series, with adjustment for
the other candidates):

    metric z = a + b_trend * t + sum over candidates of b_c * exposure_c + noise

- parameter: the lot ran with that parameter beyond +-3 sigma of its part's baseline;
- material: the lot used the asked lot's material lot. It can be named the cause only if that
  material's property is beyond +-3 sigma of earlier material lots: the question is whether
  this material lot did it, and other material lots that look unusual only by chance (limits
  from about ten earlier lots are rough) must not dilute the answer;
- machine: a ramp from 0 to 1 over the window, on lots of the asked lot's machine only, so it
  measures extra growth on that machine beyond the common trend `t` (wear grows slowly).

A decoy was exposed on lots where the metric stayed normal, so with the real cause in the same
model its effect comes out near zero. The candidate with the largest |t| statistic is the
answer if it exceeds `T_MIN`; otherwise "none". `WINDOW` and `T_MIN` were fixed before any
case was scored.

Why not Granger causality or a causal graph (PC algorithm)? Both need causes that vary on
their own and act with a lag. Here a cause acts on the same lot and switches on as a step, so
what tells causes apart is when each switched on and whether the metric moved with it.

It uses only data up to the asked lot, like every investigator in `evaluate.py`.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .cases import Case
from .config import LineConfig
from .detectors import ewma
from .source import LineData
from .tools import OFF, material_z, parameter_z, tool_rules

WINDOW = 60   # recent lots, all parts, ending at the asked lot
T_MIN = 3.0   # |t| an effect needs to count as a cause
# EWMA on a parameter's z, for version 2's parameter exposure: textbook lambda and 3-sigma limit, the
# same defaults as the Tennessee Eastman comparison. Its spread is sigma * sqrt(lam / (2 - lam)).
LAM = 0.2
EWMA_LIMIT = 3.0 * np.sqrt(LAM / (2 - LAM))


@dataclass
class Effect:
    cause: str          # parameter | material | machine
    name: str           # the parameter, material lot or machine it refers to
    exposed_lots: int
    effect: float       # sigma of the metric, other candidates held fixed
    t: float            # NaN when it cannot be told apart from the other candidates
    eligible: bool = True  # False: a material lot whose property is not unusual
    same_as: str = ""   # dropped: exposed on exactly the lots of this kept candidate's cause


def exposures(cfg: LineConfig, case: Case, data: LineData, series: pd.DataFrame,
              v2: bool = False) -> tuple[pd.DataFrame, dict[str, tuple[str, str]]]:
    """The window's metric z and one column per candidate exposure, oldest lot first.

    `v2`: a lot is also exposed to a parameter when an EWMA of the parameter's z, over all
    lots in time order, is beyond its limit. A sustained step smaller than 3 sigma then counts
    after a few lots, where the 3-sigma test alone never sees it."""
    s = series[series["metric"] == case.metric].sort_values(["finished_at", "lot_id"])
    df = s.tail(WINDOW)[["lot_id", "machine", "material_lot", "z"]].reset_index(drop=True)
    df["trend"] = np.linspace(0, 1, len(df))
    station = cfg.station_of(case.metric)
    columns: dict[str, tuple[str, str]] = {}
    for param in station.params:
        pz = parameter_z(cfg, data, param)
        z = pz.set_index("lot_id")["z"]
        off = df["lot_id"].map(z).abs() > OFF
        if v2:
            e = ewma(pz["z"].fillna(0.0).to_numpy()[None, :], LAM)[0]
            off |= df["lot_id"].map(pd.Series(np.abs(e) > EWMA_LIMIT, index=pz["lot_id"]))
        df[f"param:{param}"] = off.astype(float)
        columns[f"param:{param}"] = ("parameter", param)
    if station.uses_material:
        asked = df["material_lot"].iloc[-1]
        df["material"] = (df["material_lot"] == asked).astype(float)
        columns["material"] = ("material", asked)
    machine = df["machine"].iloc[-1]
    df["machine"] = (df["machine"] == machine) * df["trend"]
    columns["machine"] = ("machine", machine)
    return df, columns


def effects(cfg: LineConfig, case: Case, data: LineData, series: pd.DataFrame,
            v2: bool = False) -> list[Effect]:
    """Each candidate's effect on the metric with the others held fixed, largest |t| first.

    `v2`: parameter exposures as in `exposures(v2=True)`, and a material lot that cannot be
    named (its property is not unusual) is left out of the fit. Kept in, it shares the effect
    of a cause that began inside it and can hide that cause."""
    df, columns = exposures(cfg, case, data, series, v2)
    names = ["trend", *columns]
    x = np.column_stack([np.ones(len(df)), df[names].to_numpy(float)])
    y = df["z"].to_numpy(float)
    keep = ~np.isnan(y)
    x, y = x[keep], y[keep]
    unusual = True
    if "material" in columns:
        z = material_z(data).set_index("material_lot")["z"]
        unusual = bool(abs(z.get(columns["material"][1], np.nan)) > OFF)
    left_out = {names.index("material") + 1} if v2 and not unusual else set()
    # A candidate never exposed in the window, or exposed on exactly the same lots as another,
    # cannot be estimated: it is dropped from the fit and reported with t = NaN.
    use = [0]
    for j in range(1, x.shape[1]):
        trial = x[:, [*use, j]]
        if (j not in left_out and x[:, j].std() > 0
                and np.linalg.matrix_rank(trial) == len(use) + 1):
            use.append(j)
    # A dropped candidate that is, up to the trend, the same column as a kept one: the data
    # cannot tell the two apart, whichever was kept.
    same_as = {}
    for j in range(2, x.shape[1]):
        if j not in use and j not in left_out and x[:, j].std() > 0:
            same_as[j] = next((columns[names[k - 1]][0] for k in use[2:]
                               if np.linalg.matrix_rank(x[:, [0, 1, k, j]]) == 3), "")
    beta, *_ = np.linalg.lstsq(x[:, use], y, rcond=None)
    resid = y - x[:, use] @ beta
    dof = max(len(y) - len(use), 1)
    cov = (resid @ resid / dof) * np.linalg.pinv(x[:, use].T @ x[:, use])
    found = []
    for j, col in enumerate(names, start=1):
        if col == "trend":
            continue
        cause, name = columns[col]
        exposed = int((df[col].to_numpy()[keep] > 0).sum())
        if j in use:
            k = use.index(j)
            found.append(Effect(cause, name, exposed, float(beta[k]),
                                float(beta[k] / np.sqrt(cov[k, k])),
                                unusual or cause != "material"))
        else:
            found.append(Effect(cause, name, exposed, float("nan"), float("nan"),
                                unusual or cause != "material", same_as.get(j, "")))
    return sorted(found, key=lambda e: -abs(e.t) if not np.isnan(e.t) else 0.0)


def causal_triage(cfg: LineConfig, case: Case, data: LineData, series: pd.DataFrame,
                  v2: bool = False) -> str:
    """Investigator for `evaluate.evaluate_cases`: the candidate whose adjusted effect is
    clearest, or "none" if no effect reaches `T_MIN`. Eligible candidates exposed on exactly
    the same lots as it are answered with it ("can't tell", e.g. "material|parameter")."""
    every = effects(cfg, case, data, series, v2)
    found = [e for e in every if not np.isnan(e.t) and e.eligible]
    if not found or abs(found[0].t) <= T_MIN:
        return "none"
    top = found[0].cause
    return "|".join(sorted({top, *(e.cause for e in every if e.eligible and e.same_as == top)}))


def causal_v2(cfg: LineConfig, case: Case, data: LineData, series: pd.DataFrame) -> str:
    """`causal_triage` version 2: EWMA parameter exposures, ordinary material lot left out.
    Built on the original build cases and the hard set; scored on final2 and hard3."""
    return causal_triage(cfg, case, data, series, v2=True)


def v2_then_rules(cfg: LineConfig, case: Case, data: LineData, series: pd.DataFrame) -> str:
    """`causal_then_rules` with `causal_v2` as the first stage."""
    answer = causal_v2(cfg, case, data, series)
    return answer if answer != "none" else tool_rules(cfg, case, data, series)


def causal_then_rules(cfg: LineConfig, case: Case, data: LineData, series: pd.DataFrame
                      ) -> str:
    """Two-stage investigator: causal triage if it names a cause, otherwise the rules.

    Causal triage rarely names a wrong cause but often says "none" when the cause has touched
    only one or two lots; the rules (`tools.tool_rules`) answer from the first lot but name a
    wrong cause more often. When causal triage finds no clear effect, the rules decide,
    including whether the answer is "none". This combination was chosen after seeing both
    methods' answers on the original and fresh case sets, so it is scored on the "final" set.
    """
    answer = causal_triage(cfg, case, data, series)
    return answer if answer != "none" else tool_rules(cfg, case, data, series)
