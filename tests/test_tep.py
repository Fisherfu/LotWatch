"""TEP adapter and scoring, on small synthetic arrays: the real data is never needed in CI."""

import numpy as np
import pandas as pd
import pytest

from lotwatch.spc import Limits
from lotwatch.tep import FILE_NAMES, TEPData, convert, load
from lotwatch.tep_evaluate import alarms, fit_limits, score_fault


def fake_tep(faults, runs, samples, seed=0) -> pd.DataFrame:
    grid = pd.MultiIndex.from_product(
        [faults, range(1, runs + 1), range(1, samples + 1)],
        names=["faultNumber", "simulationRun", "sample"]).to_frame(index=False)
    rng = np.random.default_rng(seed)
    values = pd.DataFrame(rng.normal(size=(len(grid), 52)),
                          columns=[f"xmeas_{i}" for i in range(1, 42)]
                          + [f"xmv_{i}" for i in range(1, 12)])
    return pd.concat([grid.astype(float), values], axis=1)


def test_convert_rebuilds_the_grid(tmp_path):
    rdata = pytest.importorskip("rdata")
    df = fake_tep([1, 2], runs=3, samples=4)
    (tmp_path / "raw").mkdir()
    shuffled = df.sample(frac=1, random_state=0).reset_index(drop=True)
    rdata.write_rda(tmp_path / "raw" / FILE_NAMES["faulty_testing"], {"faulty_testing": shuffled})
    data = load(tmp_path, "faulty_testing")
    assert data.values.shape == (2, 3, 4, 52)
    assert data.faults == [1, 2] and data.variables[0] == "xmeas_1"
    row = df[(df.faultNumber == 2) & (df.simulationRun == 3) & (df["sample"] == 4)]
    np.testing.assert_allclose(data.values[1, 2, 3], row.iloc[0, 3:].to_numpy(), rtol=1e-6)


def test_convert_rejects_an_incomplete_grid(tmp_path):
    rdata = pytest.importorskip("rdata")
    df = fake_tep([1], runs=2, samples=4).iloc[:-1]
    (tmp_path / "raw").mkdir()
    rdata.write_rda(tmp_path / "raw" / FILE_NAMES["faulty_testing"], {"faulty_testing": df})
    with pytest.raises(ValueError, match="grid"):
        convert(tmp_path, "faulty_testing")


def test_constant_variable_is_not_monitored():
    x = np.random.default_rng(0).normal(size=(1, 2, 50, 3)).astype(np.float32)
    x[..., 1] = 7.0
    limits = fit_limits(TEPData(x, [0], ["a", "b", "c"]))
    assert limits[1] is None and limits[0] is not None
    assert not alarms(np.full((1, 5, 3), 7.0), [None, None, None]).any()


def test_tep_no_look_ahead():
    """Cutting a run short must not change any earlier alarm."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=(4, 200, 3))
    x[:, 120:, 0] += 1.5  # a shift that completes rule 2 and rule 5 patterns
    limits = [Limits(0.0, 1.0)] * 3
    full = alarms(x, limits)
    for cut in (10, 60, 121, 150):
        np.testing.assert_array_equal(alarms(x[:, :cut], limits), full[:, :cut])


def test_score_fault():
    alarm = np.zeros((2, 10), bool)
    alarm[0, 1] = True         # false alarm before the fault
    alarm[0, 6:] = True        # run 0: detected 2 samples after onset
    onset = 4
    s = score_fault(alarm, onset)
    assert s["detection_rate"] == pytest.approx(4 / 12)
    assert s["runs_detected"] == 0.5
    assert s["median_delay_min"] == 6  # 2 samples x 3 minutes
