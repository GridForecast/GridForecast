"""Tests for the dashboard: its numbers, and that every tab renders without errors."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))

import charts


@pytest.fixture
def preds() -> pd.DataFrame:
    """40 days of predictions: our error is always 50 MW, ENTSO-E's 100 MW."""
    idx = pd.date_range("2026-01-01", periods=40 * 96, freq="15min", tz="Europe/Madrid",
                        name="timestamp")
    actual = pd.Series(1000 + 100 * np.sin(np.arange(len(idx)) / 96 * 2 * np.pi), index=idx)
    return pd.DataFrame({
        "actual": actual, "gbm": actual + 50, "entsoe": actual - 100,
        "naive_24h": actual + 200, "naive_168h": actual + 300,
        "gbm_lo80": actual + 10, "gbm_hi80": actual + 90,  # never contains the actual
        "gbm_lo90": actual - 10, "gbm_hi90": actual + 110,  # always contains it
    })


def test_improvement_and_coverage(preds):
    result = charts.improvement(preds)
    assert result["ours"] == pytest.approx(50)
    assert result["entsoe"] == pytest.approx(100)
    assert result["gain"] == pytest.approx(50)
    assert charts.inside_interval(preds).mean().to_dict() == {"80": 0, "90": 1}


def test_rolling_coverage_waits_for_a_full_week(preds):
    rolling = charts.rolling_coverage(preds)
    assert rolling["90"].isna().sum() == 6
    assert (rolling["90"].dropna() == 100).all()


def test_fold_mix_keeps_the_total_and_drops_consumption():
    silver = pd.DataFrame({
        "demand": [9.0], "gen_solar": [1.0], "gen_hydro_water_reservoir": [2.0],
        "gen_waste": [3.0], "gen_hydro_pumped_storage_consumption": [50.0],
    })
    mix = charts.fold_mix(silver)
    assert mix.loc[0, "Other"] == 3
    assert mix.sum(axis=1).tolist() == [6]


def test_every_tab_renders(preds, tmp_path, monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    (tmp_path / "data/gold").mkdir(parents=True)
    (tmp_path / "data/silver").mkdir(parents=True)
    for target in ("demand", "solar", "wind"):
        for suffix in ("", "_year"):
            preds.to_parquet(tmp_path / f"data/gold/{target}_predictions{suffix}.parquet")
    pd.DataFrame({"gen_solar": preds["actual"], "gen_waste": 5.0}).to_parquet(
        tmp_path / "data/silver/es_silver.parquet")
    monkeypatch.chdir(tmp_path)

    app = testing.AppTest.from_file(str(APP / "dashboard.py"), default_timeout=60).run()
    assert not app.exception
    assert [t.label for t in app.tabs] == [
        "Overview", "Forecast", "Errors", "Uncertainty", "Generation mix"]
    assert "50.0%" in [m.value for m in app.metric]
