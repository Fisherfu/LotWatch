"""Detectors and the matched false alarm comparison, on small synthetic arrays."""

import numpy as np
import pytest

from lotwatch.detectors import EWMA, PCA, Shewhart, ewma, threshold
from lotwatch.tep_evaluate import compare_arrays, detectors


def correlated(runs, samples, seed=0, variables=6):
    """Fault-free data with two latent factors, plus a constant variable."""
    rng = np.random.default_rng(seed)
    factors = rng.normal(size=(runs, samples, 2))
    mix = np.random.default_rng(99).normal(size=(2, variables))
    x = factors @ mix + 0.3 * rng.normal(size=(runs, samples, variables))
    return np.concatenate([x, np.full((runs, samples, 1), 5.0)], axis=-1)


def test_ewma_matches_the_recursion():
    z = np.random.default_rng(0).normal(size=(2, 30, 3))
    e, lam = np.zeros(z.shape), 0.3
    for t in range(z.shape[1]):
        e[:, t] = lam * z[:, t] + (1 - lam) * (e[:, t - 1] if t else 0)
    np.testing.assert_allclose(ewma(z, lam), e)
    np.testing.assert_allclose(ewma(z, 1.0), z)
    with pytest.raises(ValueError):
        ewma(z, 0)


def test_ewma_restarts_each_run():
    z = np.zeros((2, 5, 1))
    z[0] = 10.0
    assert not ewma(z, 0.2)[1].any()


def test_threshold_gives_the_target_rate():
    stat = np.random.default_rng(0).exponential(size=(50, 200))
    assert (stat > threshold(stat, 0.05)).mean() == pytest.approx(0.05, abs=1e-3)


def test_constant_variable_is_ignored():
    train = correlated(5, 100)
    assert Shewhart.fit(train).scaler.keep.tolist() == [True] * 6 + [False]
    assert np.isfinite(EWMA.fit(train)(train)).all()
    assert np.isfinite(PCA.fit(train).spe(train)).all()


def test_pca_finds_the_latent_factors():
    train = correlated(20, 200)
    pca = PCA.fit(train, explained=0.8)
    assert pca.components == 2
    assert pca.t2(train).mean() == pytest.approx(2, rel=0.05)  # mean of chi-squared(k)
    broken = train.copy()
    broken[..., 0] += 3  # breaks the correlation, so it leaves the model plane
    assert np.median(pca.spe(broken)) > 5 * np.median(pca.spe(train))


@pytest.mark.parametrize("name", list(detectors(correlated(5, 100))))
def test_detectors_have_no_look_ahead(name):
    train, x = correlated(5, 100), correlated(3, 80, seed=1)
    stat = detectors(train)[name]
    full = stat(x)
    for cut in (1, 10, 50):
        np.testing.assert_allclose(stat(x[:, :cut]), full[:, :cut])


def test_compare_detects_a_large_shift_at_the_target_rate():
    train, free = correlated(20, 200), correlated(10, 200, seed=1)
    faulty = np.stack([correlated(10, 200, seed=2), correlated(10, 200, seed=3)])
    faulty[0, :, 100:, 0] += 10  # fault 1: large step; fault 2: nothing happens
    overall, detection, delay = compare_arrays(train, free, faulty, [1, 2], onset=100,
                                               false_alarm_rate=0.02)
    assert overall["false_alarm_rate_train"].tolist() == pytest.approx([0.02] * 5, abs=1e-3)
    assert (overall["false_alarm_rate_test"] < 0.06).all()
    methods = [c for c in detection.columns if c != "fault"]
    assert (detection.loc[0, methods] > 0.9).all()  # the step is found by every method
    assert (detection.loc[1, methods] < 0.06).all()  # no fault: only false alarms
    assert (delay.loc[0, methods] <= 9).all()  # within three samples
