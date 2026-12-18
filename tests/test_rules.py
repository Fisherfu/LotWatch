"""Rule gates on small hand-built cases."""

import numpy as np
import pandas as pd
import pytest

from lotwatch.rules import Gates, eta_squared, validate, within_part
from lotwatch.simulate import RULE_KINDS, rule_benchmark


def lots(n=2000, parts=4, seed=0):
    rng = np.random.default_rng(seed)
    part = rng.integers(0, parts, n)
    finished = pd.Timestamp("2026-01-01") + pd.to_timedelta(
        np.sort(rng.uniform(0, 180, n)), unit="D")
    return rng, part, pd.DataFrame({"part": [f"P{p}" for p in part], "finished_at": finished})


def test_part_offsets_alone_make_no_within_part_relation():
    rng, part, frame = lots()
    offset = np.array([0.0, 3.0, 6.0, 9.0])[part]
    frame["x"] = offset + rng.normal(size=len(frame))
    frame["y"] = offset + rng.normal(size=len(frame))
    assert frame["x"].corr(frame["y"]) > 0.8
    r, p = within_part(frame, "x", "y")
    assert abs(r) < 0.1 and p > 0.01
    assert eta_squared(frame, "y") > 0.8


def test_simpsons_paradox_is_reported_with_the_within_part_sign():
    rng, part, frame = lots()
    offset = np.array([0.0, 3.0, 6.0, 9.0])[part]
    x_within = rng.normal(size=len(frame))
    frame["x"] = offset + x_within
    frame["y"] = 2 * offset - 0.4 * x_within + rng.normal(size=len(frame))
    row = validate(frame, [("x", "y")]).iloc[0]
    assert row["pooled_r"] > 0.5 and row["within_r"] < -0.3
    assert row["passed"]


def test_a_relation_in_one_month_only_fails_the_stability_gate():
    rng, _, frame = lots()
    frame["x"] = rng.normal(size=len(frame))
    january = (frame["finished_at"].dt.month == 1).to_numpy()
    frame["y"] = np.where(january, 2.0 * frame["x"], 0.0) + rng.normal(size=len(frame))
    row = validate(frame, [("x", "y")]).iloc[0]
    assert row["gate_fdr"] and not row["gate_stable"] and not row["passed"]


def test_a_small_effect_fails_the_within_part_gate():
    rng, _, frame = lots(n=6000)
    frame["x"] = rng.normal(size=len(frame))
    frame["y"] = 0.07 * frame["x"] + rng.normal(size=len(frame))
    row = validate(frame, [("x", "y")]).iloc[0]
    assert row["p"] < 0.01 and row["gate_fdr"]  # clearly significant ...
    assert not row["gate_within"] and not row["passed"]  # ... but too small to act on


def test_fdr_controls_many_noise_candidates():
    rng, _, frame = lots(n=500)
    noise = rng.normal(size=(len(frame), 200))
    candidates = [(f"x{i}", f"y{i}") for i in range(100)]
    frame = pd.concat([frame, pd.DataFrame(noise, columns=[c for pair in candidates
                                                            for c in pair])], axis=1)
    out = validate(frame, candidates, Gates(min_month_lots=10))
    assert (out["p"] < 0.05).sum() >= 1  # some raw hits by chance ...
    assert out["gate_fdr"].sum() <= 1     # ... which the FDR gate removes


def test_benchmark_truth_matches_its_kinds():
    frame, truth = rule_benchmark(0, lots=300)
    assert len(truth) == sum(count for count, _ in RULE_KINDS.values())
    assert set(truth["x"]) | set(truth["y"]) <= set(frame.columns)
    assert truth.loc[truth["kind"] == "reversed", "sign"].eq(-1).all()
    assert truth.loc[truth["kind"].isin(["noise", "part_only", "one_month"]), "sign"].eq(0).all()


def test_empty_candidate_list():
    _, _, frame = lots(n=50)
    assert validate(frame, []).empty


@pytest.mark.parametrize("gate", ["gate_fdr", "gate_stable", "gate_within", "passed"])
def test_gates_are_boolean(gate):
    rng, _, frame = lots(n=400)
    frame["x"], frame["y"] = rng.normal(size=(2, len(frame)))
    assert validate(frame, [("x", "y")])[gate].dtype == bool
