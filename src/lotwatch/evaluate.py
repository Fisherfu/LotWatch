"""Score the engine against injected faults, over many random seeds."""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .alerts import ingest
from .causal import causal_then_rules, causal_triage, causal_v2, v2_then_rules
from .config import LineConfig
from .engine import run
from .simulate import SyntheticSource
from .store import Store
from .tools import tool_rules
from .triage import triage, triage_alert


def _one_seed(cfg: LineConfig, seed: int, by_part: bool, faults=True) -> list[dict]:
    source = SyntheticSource(cfg, seed, faults)
    data = source.fetch()
    result = run(cfg, data, by_part)
    events = result.events[result.events["kind"] == "spc"]
    order = {lot: i for i, lot in enumerate(data.lots["lot_id"])}
    with tempfile.TemporaryDirectory() as tmp:  # group events exactly as production does
        store = Store(Path(tmp) / "eval.sqlite")
        ingest(cfg, store, events)
        alerts = store.alerts()
    rows = []
    for fault_id, t in source.truth.groupby("fault_id"):
        metric, cause = t["metric"].iloc[0], t["cause"].iloc[0]
        hits = events[(events["subject"] == metric) & events["lot_id"].isin(t["lot_id"])]
        row = {"fault": fault_id, "cause": cause, "detected": len(hits) > 0,
               "flagged_share": hits["lot_id"].nunique() / len(t),
               "delay_lots": None, "triage_first": None, "triage_alert": None}
        if len(hits):
            first = hits.iloc[0]["lot_id"]
            row["delay_lots"] = order[first] - order[t["lot_id"].iloc[0]]
            in_fault = set(hits["lot_id"])
            alert = max((a for a in alerts if a["subject"] == metric),
                        key=lambda a: len(in_fault & set(a["lots"])))
            for name, found in (
                ("triage_first", triage(cfg, data, result.series, first, metric)),
                ("triage_alert", triage_alert(cfg, data, result.series, alert["lots"], metric)),
            ):
                row[name] = found[0]["verdict"] == "suspect" and found[0]["cause"] == cause
        rows.append(row)
    return rows


def _false_alarm_rate(cfg: LineConfig, seed: int, by_part: bool) -> float:
    """Share of monitored measurements flagged on a line with no faults at all."""
    series = run(cfg, SyntheticSource(cfg, seed, faults=False).fetch(), by_part).series
    live = series[series["monitored"]]
    return float((live["rules"] != "").mean())


def evaluate(cfg: LineConfig, seeds: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    detail, overall = [], []
    for name, by_part in (("per part", True), ("pooled (naive)", False)):
        df = pd.DataFrame([r for s in range(seeds) for r in _one_seed(cfg, 1000 + s, by_part)])
        for cause, g in df.groupby("cause"):
            found = g[g["detected"]]
            detail.append({
                "limits": name, "fault": cause, "detected": g["detected"].mean(),
                "median_delay_lots": found["delay_lots"].median() if len(found) else None,
                **{c: found[c].astype(float).mean() if len(found) else None
                   for c in ("triage_first", "triage_alert")}})
        rates = [_false_alarm_rate(cfg, 1000 + s, by_part) for s in range(seeds)]
        overall.append({"limits": name, "detected": df["detected"].mean(),
                        "false_alarm_rate": sum(rates) / len(rates)})
    return pd.DataFrame(overall), pd.DataFrame(detail)


HARDER_SCALES = (1.0, 0.75, 0.5, 0.35, 0.25, 0.0)


def evaluate_harder(cfg: LineConfig, scales=HARDER_SCALES, seeds: int = 30) -> pd.DataFrame:
    """Per-part limits and triage on smaller faults, apart or all starting together.

    Each scale shrinks every fault's shift and its cause's trace (see `simulate.plan_faults`).
    Scale 0 keeps the fault windows but moves nothing: what is "detected" there is chance.
    Returns, per layout, scale and cause: share of faults detected, share of fault lots
    flagged, median delay, and triage correct at the first flagged lot and over the alert.
    """
    from .simulate import plan_faults

    rows = []
    for together in (False, True):
        for scale in scales:
            faults = plan_faults(cfg.n_lots, scale, together)
            sizes = {f.cause: f.size for f in faults}
            for s in range(seeds):
                for r in _one_seed(cfg, 1000 + s, True, faults):
                    rows.append({"faults": "together" if together else "apart",
                                 "scale": scale, "shift_sigma": sizes[r["cause"]], **r})
    df = pd.DataFrame(rows)
    keys = ["faults", "scale", "cause"]
    found = df[df["detected"]]
    table = df.groupby(keys, sort=False).agg(
        shift_sigma=("shift_sigma", "first"), detected=("detected", "mean"),
        flagged_share=("flagged_share", "mean")).reset_index()
    extra = found.groupby(keys, sort=False).agg(
        median_delay_lots=("delay_lots", "median"),
        triage_first=("triage_first", lambda x: x.astype(float).mean()),
        triage_alert=("triage_alert", lambda x: x.astype(float).mean())).reset_index()
    return table.merge(extra, on=keys, how="left")


def evaluate_rules(seeds: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score the rule gates on candidates with a known answer.

    Returns (share of candidates of each kind that survive each stage, precision and recall of
    the naive pooled test and of the three gates against the useful kinds).
    """
    from .rules import validate
    from .simulate import RULE_KINDS, USEFUL_KINDS, rule_benchmark

    frames = []
    for seed in range(seeds):
        frame, truth = rule_benchmark(2000 + seed)
        frames.append(validate(frame, list(zip(truth["x"], truth["y"]))).merge(
            truth, on=["x", "y"]))
    df = pd.concat(frames, ignore_index=True)
    df["naive"] = df["pooled_p"] < 0.05
    df["within_p"] = df["p"] < 0.05
    df["fdr"] = df["gate_fdr"]
    df["fdr_stable"] = df["gate_fdr"] & df["gate_stable"]
    stages = ["naive", "within_p", "fdr", "fdr_stable", "passed"]
    survive = df.groupby("kind")[stages].mean().reindex(list(RULE_KINDS)).reset_index()
    useful = df["kind"].isin(USEFUL_KINDS)
    scores = []
    for name, accepted, r in (("pooled p < 0.05 (naive)", df["naive"], df["pooled_r"]),
                              ("three gates", df["passed"], df["within_r"])):
        # A rule is right only if it is useful and points the right way.
        right = accepted & useful & (np.sign(r) == df["sign"])
        scores.append({"method": name, "accepted_per_seed": accepted.sum() / seeds,
                       "precision": float(right.sum() / accepted.sum()) if accepted.any() else None,
                       "recall": float(right.sum() / useful.sum()),
                       "wrong_sign_per_seed": float((accepted & useful & ~right).sum() / seeds)})
    return survive, pd.DataFrame(scores)


def _rank_zone_rate(cfg: LineConfig, data) -> float:
    """Share of lots a rank-based signal would flag on a line with no faults.

    The signal: the lot ranks in the top third of its part's last `high_risk_window_days`.
    It is a rank, so it flags about a third of a stable process; kept as a reference only.
    """
    df = data.measurements.merge(data.lots, on="lot_id").sort_values(["finished_at", "lot_id"])
    window = pd.Timedelta(days=cfg.high_risk_window_days)
    flags = []
    for _, g in df.groupby(["metric", "part"]):
        t, v = g["finished_at"].to_numpy(), g["value"].to_numpy(float)
        starts = np.searchsorted(t, t - window, side="left")
        ends = np.searchsorted(t, t, side="left")
        flags += [(v[s:e] < v[i]).mean() > 2 / 3 for i, (s, e) in enumerate(zip(starts, ends))
                  if e - s >= cfg.high_risk_min_lots]
    return float(np.mean(flags))


def evaluate_alerts(cfg: LineConfig, seeds: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Each alert kind of a line against the injected faults, and on a line with none.

    Returns (per kind and fault: share of seeds detected and median delay; per kind: alerts
    opened per 30 days on a fault-free line, after merging and cooldown).
    """
    window = pd.Timedelta(days=cfg.drift_window_days)
    detail, quiet = [], []
    for s in range(seeds):
        source = SyntheticSource(cfg, 1000 + s)
        data = source.fetch()
        events = run(cfg, data).events
        finished = data.lots.set_index("lot_id")["finished_at"]
        order = {lot: i for i, lot in enumerate(data.lots["lot_id"])}
        for fault_id, t in source.truth.groupby("fault_id"):
            metric, cause = t["metric"].iloc[0], t["cause"].iloc[0]
            start, stop = finished[t["lot_id"].iloc[0]], finished[t["lot_id"].iloc[-1]]
            for kind in cfg.alert_kinds:
                e = events[events["kind"] == kind]
                if kind == "drift":  # about a station and a period, not a lot
                    hits = e[(e["subject"] == cfg.station_of(metric).code)
                             & e["finished_at"].between(start, stop + window)]
                    delay = (hits["finished_at"].min() - start) / pd.Timedelta(days=1)
                    unit = "days"
                else:
                    hits = e[e["lot_id"].isin(t["lot_id"])]
                    if kind != "yield":
                        hits = hits[hits["subject"] == metric]
                    delay = (min(order[x] for x in hits["lot_id"]) - order[t["lot_id"].iloc[0]]
                             if len(hits) else None)
                    unit = "lots"
                detail.append({"kind": kind, "fault": cause, "detected": len(hits) > 0,
                               "delay": delay if len(hits) else None, "delay_unit": unit})
        clean = SyntheticSource(cfg, 1000 + s, faults=False).fetch()
        clean_events = run(cfg, clean).events
        with tempfile.TemporaryDirectory() as tmp:  # merge and cool down as production does
            store = Store(Path(tmp) / "eval.sqlite")
            ingest(cfg, store, clean_events)
            alerts = pd.DataFrame(store.alerts())
        days = (clean.lots["finished_at"].max() - clean.lots["finished_at"].min()).days
        for kind in cfg.alert_kinds:
            opened = int((alerts["kind"] == kind).sum()) if len(alerts) else 0
            quiet.append({"kind": kind, "alerts_per_30_days": opened / days * 30})
        quiet.append({"kind": "rank zone (reference)", "lots_flagged": _rank_zone_rate(cfg, clean)})
    df = pd.DataFrame(detail)
    found = (df.groupby(["kind", "fault"])
             .agg(detected=("detected", "mean"), median_delay=("delay", "median"),
                  delay_unit=("delay_unit", "first")).reset_index())
    return found, pd.DataFrame(quiet).groupby("kind").mean().reset_index()


def _triage_answer(findings: list[dict]) -> str:
    top = findings[0]
    return top["cause"] if top["verdict"] == "suspect" else "none"


def triage_first(cfg: LineConfig, case, data, series: pd.DataFrame) -> str:
    """Rule-based triage of the lot the question is asked at."""
    return _triage_answer(triage(cfg, data, series, case.lot_id, case.metric))


def triage_whole_alert(cfg: LineConfig, case, data, series: pd.DataFrame) -> str:
    """Rule-based triage of every lot of the alert so far, by majority."""
    return _triage_answer(triage_alert(cfg, data, series, list(case.alert_lots), case.metric))


INVESTIGATORS = {"triage (asked lot)": triage_first, "triage (whole alert)": triage_whole_alert,
                 # The agent's tools and stated rules, applied by code: no language model.
                 "rules on agent tools": tool_rules,
                 # Each candidate's effect with the others held fixed (causal.py).
                 "causal (adjusted effects)": causal_triage,
                 # Causal triage when it names a cause, otherwise the rules.
                 "causal, else rules": causal_then_rules,
                 # Version 2: EWMA parameter exposures, ordinary material lot left out.
                 "causal v2": causal_v2, "causal v2, else rules": v2_then_rules}


def evaluate_cases(lines: dict[str, LineConfig], investigators=None, cases=None,
                   split: str | None = None, case_set: str = "original"
                   ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Score investigators on cases with a known cause.

    An investigator is `f(cfg, case, data, series) -> answer` (see `cases.is_answer`). It gets
    the line's data and scored series only up to the lot the question is asked at.

    `split` keeps only "dev" or "test" cases. `case_set` picks one of `cases.CASE_SETS`.

    Returns (accuracy per scenario, accuracy per split, every answer).
    """
    from .cases import all_cases, as_of, is_answer

    investigators = investigators or INVESTIGATORS
    rows = []
    for case, truth, data, result in cases or all_cases(lines, case_set):
        if split and truth.split != split:
            continue
        cfg = lines[case.line]
        seen = as_of(data, case.lot_id)
        series = result.series[result.series["lot_id"].isin(seen.lots["lot_id"])]
        for name, investigate in investigators.items():
            answer = investigate(cfg, case, seen, series)
            if not is_answer(answer):
                raise ValueError(f"{name} answered {answer!r} on {case.case_id}")
            rows.append({"case": case.case_id, "split": truth.split,
                         "scenario": truth.scenario, "cause": truth.cause,
                         "investigator": name, "answer": answer,
                         "correct": answer == truth.cause})
    answers = pd.DataFrame(rows)
    order = list(dict.fromkeys(answers["scenario"]))
    by_scenario = (answers.pivot_table(index="scenario", columns="investigator",
                                       values="correct", aggfunc="mean", sort=False)
                   .reindex(order).reset_index())
    by_scenario.insert(1, "cases", answers.groupby("scenario")["case"].nunique()
                       .reindex(order).to_numpy())
    by_split = answers.pivot_table(index="split", columns="investigator", values="correct",
                                   aggfunc="mean").reset_index()
    return by_scenario, by_split, answers


LATER_INVESTIGATORS = ("triage (asked lot)", "rules on agent tools", "causal (adjusted effects)",
                       "causal, else rules", "causal v2", "causal v2, else rules")


def evaluate_later(lines: dict[str, LineConfig], investigators=None,
                   case_sets=("original", "fresh")) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score investigators on fault cases asked at their 1st, 3rd, 5th and 8th flagged lot,
    over the given case sets. Returns (accuracy and precision per scenario and ask, every
    answer)."""
    from .cases import as_of, asked_later, is_answer

    investigators = investigators or {k: INVESTIGATORS[k] for k in LATER_INVESTIGATORS}
    rows = []
    for case_set in case_sets:
        for case, truth, data, result, asked in asked_later(lines, case_set=case_set):
            cfg = lines[case.line]
            seen = as_of(data, case.lot_id)
            series = result.series[result.series["lot_id"].isin(seen.lots["lot_id"])]
            ask = int(case.case_id.rpartition("@")[2])
            for name, investigate in investigators.items():
                answer = investigate(cfg, case, seen, series)
                if not is_answer(answer):
                    raise ValueError(f"{name} answered {answer!r} on {case.case_id}")
                rows.append({"case": case.case_id, "set": case_set,
                             "scenario": truth.scenario.replace(
                    "machine_early", "machine"), "ask": ask, "asked": asked,
                    "lot": int(case.lot_id.rpartition("-")[2]),
                    "cause": truth.cause, "investigator": name, "answer": answer,
                    "correct": answer == truth.cause})
    answers = pd.DataFrame(rows)
    # Lots finished (all parts) since the fault's first flagged lot: how much later "later" is.
    base = answers["case"].str.rpartition("@")[0]
    answers["lots_since_first_flag"] = answers["lot"] - answers.groupby(base)["lot"].transform(
        "min")
    named = answers.assign(named=answers["answer"] != "none")
    keys = ["scenario", "ask", "investigator"]
    table = named.groupby(keys, sort=False).agg(
        cases=("case", "nunique"), correct=("correct", "mean"),
        named=("named", "mean")).reset_index()
    table["precision"] = named[named["named"]].groupby(keys, sort=False)["correct"].mean() \
        .reindex(pd.MultiIndex.from_frame(table[keys])).to_numpy()
    return table, answers


def blame_stats(answers: pd.DataFrame) -> pd.DataFrame:
    """Per investigator: how often it is right, and how far its named causes can be trusted.

    A "can't tell" answer (two or more causes) is never correct, and is counted on its own.

    precision: of the answers that name one cause, the share that name the right one.
    can't tell on a fault: answers two or more causes.
    ... truth among them: of those, the share that include the right cause.
    wrong cause on a fault: names one wrong cause (a decoy, say), or can't tell between wrong ones.
    says none on a fault: finds no cause although there is one.
    blames something on a false alarm: names a cause where there is none.
    """
    rows = []
    for name, a in answers.groupby("investigator", sort=False):
        fault = a["cause"] != "none"
        named = a["answer"] != "none"
        unsure = a["answer"].str.contains("|", regex=False)
        single = named & ~unsure
        covers = pd.Series([c in s.split("|") for c, s in zip(a["cause"], a["answer"])],
                           index=a.index)
        unsure_fault = unsure & fault
        rows.append({
            "investigator": name, "cases": len(a), "correct": a["correct"].mean(),
            "precision": a.loc[single, "correct"].mean() if single.any() else float("nan"),
            "can't tell on a fault": unsure_fault.sum() / max(fault.sum(), 1),
            "... truth among them": (covers[unsure_fault].mean() if unsure_fault.any()
                                     else float("nan")),
            "wrong cause on a fault": (named & fault & ~covers).sum() / max(fault.sum(), 1),
            "says none on a fault": (~named & fault).sum() / max(fault.sum(), 1),
            "blames something on a false alarm": (named & ~fault).sum() / max((~fault).sum(), 1),
        })
    return pd.DataFrame(rows)


def agent_stats(records) -> pd.DataFrame:
    """How an agent worked, per run: tool use, mistakes, unsupported claims, misread checks,
    tokens, time."""
    df = pd.DataFrame([{
        "tool_calls": len(r.tool_calls), "tool_errors": r.tool_errors,
        "text_tool_calls": r.text_tool_calls, "bad_final": r.bad_final,
        "evidence": len(r.evidence), "unsupported": len(r.unsupported),
        "misreads": len(r.misreads), "violations": len(r.violations),
        "retried": bool(r.retries),
        "first_misreads": len(r.retries[0]["misreads"]) if r.retries else len(r.misreads),
        "first_violations": (len(r.retries[0]["violations"]) if r.retries
                             else len(r.violations)),
        "changed": bool(r.retries) and r.retries[0]["cause"] != (r.model_cause or r.cause),
        "settled": bool(r.model_cause) and r.model_cause != r.cause,
        "context_full": r.context_full,
        "prompt_tokens": r.prompt_tokens, "output_tokens": r.output_tokens,
        "seconds": r.seconds} for r in records])
    return pd.DataFrame([{
        "cases": len(df),
        "mean_tool_calls": df["tool_calls"].mean(),
        "tool_errors_per_case": df["tool_errors"].mean(),
        "text_tool_calls_per_case": df["text_tool_calls"].mean(),
        "bad_final_share": df["bad_final"].mean(),
        "context_full_share": df["context_full"].mean(),
        "cases_with_unsupported_claim": (df["unsupported"] > 0).mean(),
        "unsupported_share_of_evidence": df["unsupported"].sum() / max(df["evidence"].sum(), 1),
        "cases_with_misread_check_first": (df["first_misreads"] > 0).mean(),
        "retried_share": df["retried"].mean(),
        "answer_changed_on_retry_share": df["changed"].mean(),
        "cases_with_misread_check": (df["misreads"] > 0).mean(),
        "cases_breaking_rules_first": (df["first_violations"] > 0).mean(),
        "cases_breaking_rules": (df["violations"] > 0).mean(),
        "settled_share": df["settled"].mean(),
        "mean_prompt_tokens": df["prompt_tokens"].mean(),
        "mean_output_tokens": df["output_tokens"].mean(),
        "median_seconds": df["seconds"].median(),
    }])
