from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from lotwatch import pipeline
from lotwatch.alerts import set_status
from lotwatch.api import create_app
from lotwatch.config import load_lines
from lotwatch.engine import run
from lotwatch.simulate import SyntheticSource
from lotwatch.source import LineData
from lotwatch.spc import nelson, robust_limits, trimmed_mean_std

CONFIGS = Path(__file__).parents[1] / "configs"


@pytest.fixture
def cfg():
    return load_lines(CONFIGS)["DEMO-A"]


def test_robust_limits_ignore_outliers():
    x = np.random.default_rng(0).normal(10, 1, 200)
    spoiled = np.concatenate([x, [100] * 5])
    assert robust_limits(spoiled).sigma == pytest.approx(robust_limits(x).sigma, rel=0.1)


def test_constant_values_have_no_limits():
    assert robust_limits([5, 5, 5]) is None
    assert trimmed_mean_std([5, 5, 5]) is None


@pytest.mark.parametrize("rule,z,expected", [
    (1, [0, 3.1, -3.1, 2.9], [1, 2]),
    (2, [0.5] * 10, [8, 9]),
    (2, [0.5] * 8 + [-0.5], []),
    (3, [0, 1, 2, 3, 4, 5], [5]),
    (5, [2.1, 0, 2.1, 0], [2]),
    (5, [2.1, 0, -2.1], []),
])
def test_nelson(rule, z, expected):
    assert np.flatnonzero(nelson(z, [rule])[rule]).tolist() == expected


def test_no_look_ahead(cfg):
    """Cutting off the future must not change any earlier event."""
    data = SyntheticSource(cfg).fetch()
    cut = data.lots["finished_at"].iloc[650]
    keep = set(data.lots.loc[data.lots["finished_at"] <= cut, "lot_id"])

    def part(df):
        return df[df["lot_id"].isin(keep)]
    early = LineData(part(data.lots), part(data.measurements), part(data.params),
                     part(data.defects), data.materials)
    full = run(cfg, data).events
    full = full[full["finished_at"] <= cut].reset_index(drop=True)
    pd.testing.assert_frame_equal(full, run(cfg, early).events)


def test_short_history_stays_silent(cfg):
    small = replace(cfg, n_lots=40)
    assert run(small, SyntheticSource(small, faults=False).fetch()).events.empty


def test_cycle_is_idempotent(cfg, tmp_path):
    first = pipeline.run_all({cfg.code: cfg}, tmp_path, dry_run=False)[0]
    second = pipeline.run_all({cfg.code: cfg}, tmp_path, dry_run=False)[0]
    assert first["opened"] == first["notified"] > 0
    assert second["opened"] == second["notified"] == 0
    assert len((tmp_path / "outbox.jsonl").read_text().splitlines()) == first["notified"]


def test_dry_run_sends_nothing(cfg, tmp_path):
    pipeline.run_all({cfg.code: cfg}, tmp_path)
    assert not (tmp_path / "outbox.jsonl").exists()


def test_illegal_transition(cfg, tmp_path):
    pipeline.run_all({cfg.code: cfg}, tmp_path)
    store = pipeline.store_for(cfg, tmp_path)
    alert = next(a for a in store.alerts() if a["status"] == "dry_run")
    with pytest.raises(ValueError):
        set_status(store, alert["alert_id"], "notified")


def test_one_line_failing_does_not_stop_the_next(tmp_path, monkeypatch):
    class Broken(SyntheticSource):
        def fetch(self):
            if self.cfg.code == "DEMO-A":
                raise ConnectionError("source down")
            return super().fetch()
    monkeypatch.setattr(pipeline, "SyntheticSource", Broken)
    first, *rest = pipeline.run_all(load_lines(CONFIGS), tmp_path)
    assert first["error"] == "source down"
    assert rest and all(r["opened"] > 0 for r in rest)


def test_api(tmp_path):
    client = TestClient(create_app(str(CONFIGS), str(tmp_path), sync_minutes=0))
    assert client.get("/api/lines/DEMO-A/alerts").status_code == 503
    pipeline.run_all(load_lines(CONFIGS), tmp_path)
    alerts = client.get("/api/lines/DEMO-A/alerts").json()["alerts"]
    assert any(a["verification"] for a in alerts)
    series = client.get("/api/lines/DEMO-A/series",
                        params={"part": "P-100", "metric": "wall_mm"})
    assert len(series.json()) > 100
    assert client.get("/api/lines/NOPE/alerts").status_code == 404


def test_triage_names_the_injected_cause(cfg, tmp_path):
    pipeline.run_all({cfg.code: cfg}, tmp_path)
    alerts = [a for a in pipeline.store_for(cfg, tmp_path).alerts() if a["kind"] == "spc"]
    biggest = {}
    for a in sorted(alerts, key=lambda a: len(a["lots"])):
        biggest[a["subject"]] = a["findings"][0]
    assert {m: f["cause"] for m, f in biggest.items() if f["verdict"] == "suspect"} == {
        "part_weight_g": "material", "wall_mm": "parameter", "coat_um": "machine"}
