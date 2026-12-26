from itertools import pairwise

import numpy as np
import pandas as pd
import pytest

from lotwatch.cases import (
    CASE_SETS,
    FIRST_SEED,
    SCENARIOS,
    _build,
    all_cases,
    as_of,
    find,
    is_answer,
    scenarios_of,
)
from lotwatch.causal import T_MIN, causal_then_rules, causal_triage, causal_v2, effects
from lotwatch.config import load_lines
from lotwatch.evaluate import blame_stats
from lotwatch.tools import tool_rules


@pytest.fixture(scope="module")
def lines():
    return load_lines("configs")


def by_cause(found):
    return {e.cause: e for e in found}


def test_a_decoy_is_explained_away(lines):
    # The bad material lot moved the metric; the temperature step began earlier and did not.
    case, truth, seen, series = find(lines, "material_with_decoy-00")
    found = by_cause(effects(lines[case.line], case, seen, series))
    assert found["parameter"].exposed_lots > found["material"].exposed_lots
    assert found["material"].t > T_MIN and abs(found["parameter"].t) < 1
    assert causal_triage(lines[case.line], case, seen, series) == truth.cause


def test_an_ordinary_material_lot_is_never_the_answer(lines):
    for case_id in ("none-00", "parameter-00"):
        case, _, seen, series = find(lines, case_id)
        found = by_cause(effects(lines[case.line], case, seen, series))
        assert not found["material"].eligible


def test_one_exposed_lot_is_too_little_to_name_a_cause(lines):
    # Asked at the first lot of a step that lot is the only evidence; |t| is about its z.
    case, _, seen, series = find(lines, "parameter-03")
    found = by_cause(effects(lines[case.line], case, seen, series))
    assert found["parameter"].exposed_lots == 1 and abs(found["parameter"].t) < T_MIN
    assert causal_triage(lines[case.line], case, seen, series) == "none"


@pytest.mark.parametrize("case_set", [n for n in CASE_SETS if n != "original"])
def test_held_out_case_sets_are_separate(lines, case_set):
    seed, prefix = CASE_SETS[case_set]
    case, truth, *_ = next(all_cases(lines, case_set))
    assert case.case_id == f"{prefix}{next(iter(scenarios_of(case_set)))}-00"
    assert truth.split == case_set and truth.seed % 100_000 == seed
    assert find(lines, case.case_id)[0] == case
    count = max(sum(n for n, _, _ in scenarios_of(name).values()) for name in CASE_SETS)
    starts = sorted(first for first, _ in CASE_SETS.values())
    assert starts[0] == FIRST_SEED and all(b - a >= count for a, b in pairwise(starts))


def test_two_stage_keeps_a_causal_answer_and_falls_back_to_the_rules(lines):
    # material_with_decoy-00: causal triage names the material (above), so it is kept.
    # parameter-03: causal triage says none (one exposed lot), so the rules answer.
    for case_id in ("material_with_decoy-00", "parameter-03"):
        case, _, seen, series = find(lines, case_id)
        cfg = lines[case.line]
        causal = causal_triage(cfg, case, seen, series)
        expected = causal if causal != "none" else tool_rules(cfg, case, seen, series)
        assert causal_then_rules(cfg, case, seen, series) == expected


def test_blame_stats():
    answers = pd.DataFrame({
        "investigator": "x", "cause": ["material", "parameter", "none", "none"],
        "answer": ["material", "material", "none", "machine"]})
    answers["correct"] = answers["cause"] == answers["answer"]
    row = blame_stats(answers).iloc[0]
    assert row["correct"] == 0.5 and np.isclose(row["precision"], 1 / 3)
    assert row["wrong cause on a fault"] == 0.5 and row["says none on a fault"] == 0
    assert row["blames something on a false alarm"] == 0.5


def test_asking_later_gives_more_evidence(lines):
    # parameter-03, asked at its first flagged lot, has one exposed lot: too little (above).
    seed = FIRST_SEED + SCENARIOS["material"][0] + 3
    first = _build(lines, "parameter", 3, seed, hit=1)
    later = _build(lines, "parameter", 3, seed, hit=5)
    assert (first[4], later[4]) == (1, 5) and later[0].lot_id > first[0].lot_id
    assert later[0].case_id == "parameter-03@5" and first[0].lot_id == find(
        lines, "parameter-03")[0].lot_id
    case, _, data, result, _ = later
    seen = as_of(data, case.lot_id)
    series = result.series[result.series["lot_id"].isin(seen.lots["lot_id"])]
    assert causal_triage(lines[case.line], case, seen, series) == "parameter"


def test_cant_tell_answers():
    assert is_answer("material|parameter") and is_answer("machine|material|parameter")
    for bad in ("parameter|material", "material|none", "material|material", "glue"):
        assert not is_answer(bad)


def test_causes_that_start_on_the_same_lot_cannot_be_told_apart(lines):
    # The temperature step and the unusual material lot start together: nothing in the data
    # says which one moved the metric, so neither investigator may pick one by its own order.
    case, _, seen, series = find(lines, "hard/parameter_with_simultaneous_decoy-00")
    cfg = lines[case.line]
    assert tool_rules(cfg, case, seen, series) == "material|parameter"
    assert causal_triage(cfg, case, seen, series) == "material|parameter"


def test_blame_stats_counts_cant_tell_on_its_own():
    answers = pd.DataFrame({"investigator": "x", "cause": ["material", "parameter"],
                            "answer": ["material|parameter", "machine|material"]})
    answers["correct"] = answers["cause"] == answers["answer"]
    row = blame_stats(answers).iloc[0]
    assert row["correct"] == 0 and row["can't tell on a fault"] == 1
    assert row["... truth among them"] == 0.5 and row["wrong cause on a fault"] == 0.5


def test_v2_leaves_an_ordinary_material_lot_out_and_sees_a_small_step(lines):
    # A 1.75-sigma temperature step with a 3-sigma trace, asked at its 8th flagged lot: version 1
    # sees no cause; version 2's EWMA exposure finds the step, and the ordinary material lot,
    # which version 1 kept in the fit, no longer shares its effect.
    seed = CASE_SETS["hard"][0] + scenarios_of("hard")["material_small"][0]
    case, _, data, result, _ = _build(lines, "parameter_small", 0, seed, "hard", hit=8)
    seen = as_of(data, case.lot_id)
    series = result.series[result.series["lot_id"].isin(seen.lots["lot_id"])]
    cfg = lines[case.line]
    old, new = (by_cause(effects(cfg, case, seen, series, v2)) for v2 in (False, True))
    assert not np.isnan(old["material"].t) and np.isnan(new["material"].t)
    assert new["parameter"].exposed_lots > old["parameter"].exposed_lots
    assert causal_triage(cfg, case, seen, series) == "none"
    assert causal_v2(cfg, case, seen, series) == "parameter"
