"""Tests for the daily monitoring checks using synthetic predictions."""

import numpy as np
import pandas as pd

from monitor import check_coverage, check_data_arrival, check_error, monitor_target


def _predictions(days: int = 30, target: str = "demand", bad_coverage: bool = False) -> pd.DataFrame:
    """Build synthetic walk-forward predictions with 80% and 90% intervals."""
    idx = pd.date_range("2026-01-01", periods=days * 96, freq="15min", tz="Europe/Madrid")
    rng = np.random.default_rng(7)
    actual = 27_000 + rng.normal(0, 500, len(idx))
    gbm = actual + rng.normal(0, 200, len(idx))
    entsoe = actual + rng.normal(0, 220, len(idx))
    half80, half90 = 400.0, 650.0
    if bad_coverage:
        half80, half90 = 50.0, 100.0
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
    now = pd.Timestamp("2026-01-03", tz="Europe/Madrid")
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
    results = _predictions(target="wind")
    results["gbm_lo80"] = results["gbm"] - 120
    results["gbm_hi80"] = results["gbm"] + 120
    results["gbm_lo90"] = results["gbm"] - 200
    results["gbm_hi90"] = results["gbm"] + 200
    _, alerts = monitor_target("wind", results)
    assert any("wind" in a for a in alerts)


def test_monitor_target_reports_hourly_and_daily_coverage():
    stats, alerts = monitor_target("solar", _predictions())
    assert not alerts
    assert "hourly_coverage_min_90" in stats
    assert "daily_coverage_min_90" in stats
