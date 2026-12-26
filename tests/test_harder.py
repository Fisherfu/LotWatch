import numpy as np

from lotwatch.config import load_lines
from lotwatch.evaluate import evaluate_harder
from lotwatch.simulate import SyntheticSource, plan_faults


def test_scale_one_apart_is_the_standard_plan():
    cfg = load_lines("configs")["DEMO-A"]
    a, b = SyntheticSource(cfg, 1000).fetch(), SyntheticSource(
        cfg, 1000, plan_faults(cfg.n_lots, 1.0, False)).fetch()
    assert a.measurements.equals(b.measurements) and a.params.equals(b.params)


def test_smaller_faults_shrink_shift_and_trace_together():
    full, half = plan_faults(900), plan_faults(900, 0.5)
    for f, h in zip(full, half, strict=True):
        assert np.isclose(h.size, f.size / 2)
        if f.cause != "machine":  # a machine's trace is which machine it is
            assert np.isclose(h.trace, f.trace / 2)


def test_together_starts_every_fault_at_the_same_lot():
    assert len({f.start for f in plan_faults(900, together=True)}) == 1
    assert len({f.start for f in plan_faults(900)}) == 3


def test_scale_zero_moves_nothing():
    cfg = load_lines("configs")["DEMO-A"]
    plain = SyntheticSource(cfg, 1000, faults=False).fetch()
    zero = SyntheticSource(cfg, 1000, plan_faults(cfg.n_lots, 0.0)).fetch()
    assert np.allclose(plain.measurements["value"], zero.measurements["value"])


def test_evaluate_harder_shape():
    t = evaluate_harder(load_lines("configs")["DEMO-A"], scales=(1.0,), seeds=1)
    assert len(t) == 6 and set(t["faults"]) == {"apart", "together"}
    assert (t["detected"] == 1).all()
