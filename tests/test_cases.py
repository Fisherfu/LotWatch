import dataclasses

import numpy as np
import pytest

from lotwatch.cases import ANSWERS, SCENARIOS, Case, as_of, build
from lotwatch.config import load_lines
from lotwatch.evaluate import evaluate_cases
from lotwatch.simulate import Fault, SyntheticSource


@pytest.fixture(scope="module")
def lines():
    return load_lines("configs")


def test_case_carries_no_truth():
    names = {f.name for f in dataclasses.fields(Case)}
    assert names == {"case_id", "line", "metric", "part", "lot_id", "alert_lots"}


def test_every_scenario_has_a_known_answer():
    assert {cause for _, cause, _ in SCENARIOS.values()} <= set(ANSWERS)


def test_decoy_leaves_a_trace_but_moves_nothing(lines):
    cfg = lines["DEMO-A"]
    decoys = [Fault("D", "parameter", "part_weight_g", 400, 445, 0.0, effect=False),
              Fault("E", "material", "wall_mm", 500, 525, 0.0, effect=False)]
    source = SyntheticSource(cfg, 5, decoys)
    with_decoys, clean = source.fetch(), SyntheticSource(cfg, 5, faults=False).fetch()
    assert source.truth.empty
    assert np.array_equal(with_decoys.measurements["value"], clean.measurements["value"])
    temp = with_decoys.params["param"] == "mold_temp_c"
    gap = (with_decoys.params["value"] - clean.params["value"])[temp].to_numpy()
    assert np.allclose(gap[400:445], 6.0) and np.allclose(np.delete(gap, range(400, 445)), 0)
    materials = with_decoys.materials["value"] - clean.materials["value"]
    assert (materials != 0).sum() == 1


@pytest.mark.parametrize("scenario", ["parameter_with_decoy", "machine_late", "none"])
def test_case_is_an_alert_up_to_the_asked_lot(lines, scenario):
    case, truth, data, result = build(lines, scenario, 1, 3000)
    assert truth.split == "test" and truth.cause == SCENARIOS[scenario][1]
    assert case.alert_lots[-1] == case.lot_id
    finished = data.lots.set_index("lot_id")["finished_at"]
    assert finished[list(case.alert_lots)].is_monotonic_increasing
    flagged = result.series[(result.series["rules"] != "")
                            & (result.series["metric"] == case.metric)]
    assert set(case.alert_lots) <= set(flagged["lot_id"])
    assert build(lines, scenario, 1, 3000)[0] == case  # regenerated, not stored


def test_as_of_drops_everything_later(lines):
    case, _, data, _ = build(lines, "material", 0, 3000)
    seen = as_of(data, case.lot_id)
    t = data.lots.set_index("lot_id").loc[case.lot_id, "finished_at"]
    assert seen.lots["finished_at"].max() == t
    keep = set(seen.lots["lot_id"])
    for frame in (seen.measurements, seen.params, seen.defects):
        assert set(frame["lot_id"]) == keep
    assert set(seen.materials["material_lot"]) == set(seen.lots["material_lot"])


def test_investigators_see_no_later_lot(lines):
    built = [build(lines, "machine_early", 0, 3000)]
    asked = built[0][0]
    latest = built[0][2].lots.set_index("lot_id").loc[asked.lot_id, "finished_at"]

    def spy(cfg, case, data, series):
        assert data.lots["finished_at"].max() == latest
        assert series["finished_at"].max() <= latest
        return "none"

    _, _, answers = evaluate_cases(lines, {"spy": spy}, built)
    assert answers["correct"].tolist() == [False]


def test_unknown_answer_is_rejected(lines):
    built = [build(lines, "material", 0, 3000)]
    with pytest.raises(ValueError):
        evaluate_cases(lines, {"bad": lambda *_: "operator"}, built)
