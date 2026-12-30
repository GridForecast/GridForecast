"""Tests for the daily monitoring checks using synthetic predictions."""

import sys

import numpy as np
import pandas as pd
import pytest

import monitor
from monitor import (
    TARGETS,
    check_coverage,
    check_data_arrival,
    check_error,
    monitor_target,
    red_alerts,
    save_mae_history,
)

# Half-widths for sigma = 200 Gaussian noise: z_0.90 * 200 ~= 256, z_0.95 * 200 ~= 329.
HALF80, HALF90 = 260.0, 335.0


def _predictions(days: int = 30, bad_coverage: bool = False) -> pd.DataFrame:
    """Build synthetic walk-forward predictions with 80% and 90% intervals."""
    idx = pd.date_range("2026-01-01", periods=days * 96, freq="15min", tz="Europe/Madrid")
    rng = np.random.default_rng(7)
    actual = 27_000 + rng.normal(0, 500, len(idx))
    gbm = actual + rng.normal(0, 200, len(idx))
    entsoe = actual + rng.normal(0, 220, len(idx))
    half80, half90 = (50.0, 100.0) if bad_coverage else (HALF80, HALF90)
    return pd.DataFrame(
        {
            "actual": actual,
            "gbm": gbm,
            "entsoe": entsoe,
            "gbm_lo80": gbm - half80,
            "gbm_hi80": gbm + half80,
            "gbm_lo90": gbm - half90,
            "gbm_hi90": gbm + half90,
        },
        index=idx,
    )


def test_data_arrival_alert_on_stale_silver():
    idx = pd.date_range("2026-01-01", periods=96, freq="15min", tz="Europe/Madrid")
    silver = pd.DataFrame({"demand": np.full(len(idx), 27_000.0)}, index=idx)
    # 2026-01-01 23:45 -> 2026-01-03 12:00 is 36.25 h (> 26 h threshold).
    now = pd.Timestamp("2026-01-03 12:00", tz="Europe/Madrid")
    assert check_data_arrival(silver, now)
    assert not check_data_arrival(silver, idx[-1] + pd.Timedelta(hours=1))
    assert check_data_arrival(None, now)


def test_error_check_passes_when_model_beats_entsoe():
    stats, alerts = check_error(_predictions())
    assert not alerts
    assert stats["rolling_mae_gbm"] < stats["rolling_mae_entsoe"]
    assert stats["gain_vs_entsoe_pct"] > 0


def test_error_check_flags_seven_days_worse_than_entsoe():
    results = _predictions()
    dates = pd.Series(results.index.date, index=results.index)
    last_7 = set(sorted(set(dates))[-7:])
    # Make our forecast systematically worse on the last 7 days.
    results.loc[dates.isin(last_7), "gbm"] = (
        results.loc[dates.isin(last_7), "actual"] + 5_000
    )
    _, alerts = check_error(results)
    assert any("7 consecutive days" in a for a in alerts)


def test_error_check_uses_persisted_90_day_median():
    """A 14-day window still compares against 90 days of persisted daily MAE."""
    results = _predictions(days=14)
    dates = pd.Series(results.index.date, index=results.index)
    last_2 = set(sorted(set(dates))[-2:])
    results.loc[dates.isin(last_2), "gbm"] = (
        results.loc[dates.isin(last_2), "actual"] + 300
    )
    # With only 14 days, the median (~160 MW) moves with the spike and the
    # 25% rule does not fire; a 90-day history with a calmer 100 MW median
    # makes the same ~180 MW rolling MAE trigger the alert.
    history = pd.Series(
        100.0,
        index=pd.date_range("2025-10-01", periods=90, freq="D"),
    )
    assert not check_error(results, window_days=14)[1]
    _, alerts = check_error(results, window_days=14, median_history=history)
    assert any("90-day median" in a for a in alerts)


def test_save_mae_history_appends_and_keeps_last_90_days(tmp_path):
    path = tmp_path / "daily_mae.parquet"
    ours = pd.Series(
        150.0, index=pd.date_range("2026-01-01", periods=100, freq="D")
    )
    history = save_mae_history("demand", ours, path)
    assert len(history) == 90
    assert path.exists()
    assert len(save_mae_history("demand", ours.iloc[-5:], path)) == 90


def test_coverage_check_flags_undercoverage():
    good, alerts_ok = check_coverage(_predictions(), "demand")
    assert not alerts_ok
    assert 75 <= good["coverage_80"] <= 85
    assert 85 <= good["coverage_90"] <= 95

    bad, alerts_bad = check_coverage(_predictions(bad_coverage=True), "demand")
    assert any("80% interval coverage" in a for a in alerts_bad)
    assert any("90% interval coverage" in a for a in alerts_bad)
    assert bad["coverage_80"] < 75


def test_wind_gets_an_extra_watch_near_the_lower_bound():
    results = _predictions()
    # ~76.6% / ~86.4% coverage: inside the alarm bands but close to the lower bound.
    results["gbm_lo80"] = results["gbm"] - 238
    results["gbm_hi80"] = results["gbm"] + 238
    results["gbm_lo90"] = results["gbm"] - 298
    results["gbm_hi90"] = results["gbm"] + 298
    _, alerts = monitor_target("wind", results)
    assert not red_alerts(alerts)
    assert any(a.startswith("WATCH") and "wind" in a for a in alerts)


def test_solar_ignores_night_hours_in_coverage():
    results = _predictions()
    idx = results.index
    night = (idx.hour < 7) | (idx.hour >= 20)
    results.loc[night, "actual"] = 0.0
    # Clipped lower bound at 0 would trivially cover all night quarters;
    # making intervals tiny during the day must still trigger undercoverage.
    results["gbm_lo80"] = results["gbm"] - 50
    results["gbm_hi80"] = results["gbm"] + 50
    results["gbm_lo90"] = results["gbm"] - 100
    results["gbm_hi90"] = results["gbm"] + 100
    _, alerts = check_coverage(results, "solar")
    assert any("80% interval coverage" in a for a in alerts)


def test_monitor_target_reports_hourly_and_daily_coverage():
    stats, alerts = monitor_target("solar", _predictions())
    assert not alerts
    assert "hourly_coverage_min_90" in stats
    assert "daily_coverage_min_90" in stats


def test_strict_only_fails_on_red_alerts(tmp_path, monkeypatch, capsys):
    """WATCH notes must not fail the scheduled job; only RED alerts do."""
    monkeypatch.setattr(monitor, "GOLD_DIR", tmp_path / "gold")
    monkeypatch.setattr(monitor, "SILVER_DIR", tmp_path / "silver")
    monkeypatch.setattr(monitor, "MONITORING_DIR", tmp_path / "monitoring")
    monkeypatch.setattr(monitor, "MAE_HISTORY", tmp_path / "monitoring" / "daily_mae.parquet")

    now = pd.Timestamp.now(tz="Europe/Madrid")
    idx = pd.date_range(now - pd.Timedelta(hours=2), periods=96, freq="15min")
    (tmp_path / "silver").mkdir()
    pd.DataFrame({"demand": np.full(96, 27_000.0)}, index=idx).to_parquet(
        tmp_path / "silver" / "es.parquet"
    )
    (tmp_path / "gold").mkdir()
    for target in TARGETS:
        _predictions().to_parquet(tmp_path / "gold" / f"{target}_predictions.parquet")

    monkeypatch.setattr(
        monitor,
        "monitor_target",
        lambda target, results, days, median_history=None: (
            {}, [] if target != "wind" else ["WATCH: wind close to lower bound"]
        ),
    )
    monkeypatch.setattr(sys, "argv", ["monitor.py", "--strict"])
    monitor.main()  # WATCH only: no SystemExit
    assert "Report saved to" in capsys.readouterr().out
    assert (tmp_path / "monitoring" / f"report_{now:%Y-%m-%d}.md").exists()

    monkeypatch.setattr(
        monitor,
        "monitor_target",
        lambda target, results, days, median_history=None: (
            {}, [] if target != "wind" else ["RED: wind coverage below band"]
        ),
    )
    with pytest.raises(SystemExit):
        monitor.main()
