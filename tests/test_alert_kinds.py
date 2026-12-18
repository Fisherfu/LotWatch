"""High-risk, drift and rolling yield alerts on the DEMO-C line."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lotwatch.config import load_line, load_lines
from lotwatch.engine import drift_events, high_risk_events, run, score_metrics, yield_events
from lotwatch.simulate import SyntheticSource
from lotwatch.source import LineData

CONFIGS = Path(__file__).parents[1] / "configs"


@pytest.fixture(scope="module")
def cfg():
    return load_lines(CONFIGS)["DEMO-C"]


@pytest.fixture(scope="module")
def clean(cfg):
    return SyntheticSource(cfg, faults=False).fetch()


def cut(data: LineData, until: pd.Timestamp) -> LineData:
    keep = set(data.lots.loc[data.lots["finished_at"] <= until, "lot_id"])

    def part(df):
        return df[df["lot_id"].isin(keep)]
    return LineData(part(data.lots), part(data.measurements), part(data.params),
                    part(data.defects), data.materials)


@pytest.mark.parametrize("hours", [0, 7, 13])
def test_no_look_ahead(cfg, hours):
    """Cutting off the future, at any hour of the day, must not change any earlier event."""
    data = SyntheticSource(cfg).fetch()
    # Late enough that every kind has fired, including drift on the worn machine
    until = data.lots["finished_at"].iloc[2350].normalize() + pd.Timedelta(hours=hours)
    full = run(cfg, data).events
    full = full[full["finished_at"] <= until].reset_index(drop=True)
    early = run(cfg, cut(data, until)).events
    assert set(full["kind"]) == {"high_risk", "drift", "yield"}
    pd.testing.assert_frame_equal(full, early)


def test_high_risk_flags_about_its_tail_share_of_a_stable_line(cfg):
    shares = []
    for seed in range(5):
        data = SyntheticSource(cfg, 500 + seed, faults=False).fetch()
        checked = len(data.measurements) - 3 * 3 * cfg.high_risk_min_lots  # 3 metrics x 3 parts
        shares.append(len(high_risk_events(cfg, data)) / checked)
    assert np.mean(shares) == pytest.approx(cfg.high_risk_tail, rel=0.15)


def test_high_risk_waits_for_enough_history(cfg, clean):
    few = replace(cfg, high_risk_min_lots=10_000)
    assert high_risk_events(few, clean).empty


def test_drift_is_silent_while_the_out_of_control_share_holds(cfg, clean):
    series = score_metrics(cfg, clean)
    series["z"] = np.random.default_rng(0).normal(size=len(series))  # a steady 0.27% out
    assert drift_events(cfg, series).empty


def test_drift_fires_once_per_cooldown(cfg, clean):
    series = score_metrics(cfg, clean)
    series["z"] = np.random.default_rng(1).normal(size=len(series))
    late = series["finished_at"] > series["finished_at"].min() + pd.Timedelta(days=150)
    worse = late & (series["metric"] == "coat_um") & (series["part"] == "P-100")
    series.loc[worse & (np.arange(len(series)) % 4 == 0), "z"] = 5.0  # a quarter now out
    events = drift_events(cfg, series)
    assert len(events) >= 1 and set(events["subject"]) == {"COAT"}
    assert set(events["part"]) == {"P-100"}
    gaps = events["finished_at"].diff().dropna()
    assert (gaps >= pd.Timedelta(days=cfg.drift_cooldown_days)).all()
    assert (events["finished_at"].dt.hour == 0).all()  # stamped when the day was over


def test_drift_needs_enough_metrics_to_worsen(cfg, clean):
    series = score_metrics(cfg, clean)
    series["z"] = np.random.default_rng(2).normal(size=len(series))
    late = series["finished_at"] > series["finished_at"].min() + pd.Timedelta(days=150)
    series.loc[series["metric"] == "part_weight_g", "z"] = 0.0  # never out, so never worse
    worse = late & (series["metric"] == "wall_mm")  # MOLD has two metrics; only one worsens
    series.loc[worse & (np.arange(len(series)) % 3 == 0), "z"] = 5.0
    assert drift_events(cfg, series).empty


def test_rolling_yield_limits_follow_recent_history(cfg):
    data = SyntheticSource(cfg, faults=False).fetch()
    fixed = replace(cfg, yield_window_days=None)
    assert not yield_events(cfg, data).equals(yield_events(fixed, data))


def test_unknown_alert_kind_is_rejected(tmp_path):
    text = (CONFIGS / "demo_line_c.toml").read_text(encoding="utf-8")
    bad = tmp_path / "bad.toml"
    bad.write_text(text.replace('"drift", ', '"drift", "psychic", '), encoding="utf-8")
    with pytest.raises(ValueError, match="psychic"):
        load_line(bad)
