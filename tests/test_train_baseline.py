"""Tests for the baseline model: no look-ahead leakage, honest scoring, valid intervals."""

import numpy as np
import pandas as pd
import pytest

from train_baseline import (
    TARGETS,
    add_conformal_intervals,
    build_features,
    conformal_quantile,
    interval_metrics,
    metrics,
    spanish_holidays,
    walk_forward,
)


def _last_day_mask(df: pd.DataFrame) -> np.ndarray:
    return df.index.date == df.index.date.max()


def test_features_do_not_use_the_forecast_day(silver):
    """Changing demand on day D must not change any feature for day D."""
    tampered = silver.copy()
    last = _last_day_mask(silver)
    tampered.loc[last, "demand"] += 10_000

    pd.testing.assert_frame_equal(
        build_features(silver)[last], build_features(tampered)[last]
    )


def test_lags_do_not_leak_on_the_25_hour_day(silver):
    """When clocks go back, t - 24h can fall on the forecast day itself; it must be blank."""
    autumn = silver.copy()
    autumn.index = pd.date_range("2026-09-22", periods=len(silver), freq="15min",
                                 tz="Europe/Madrid")
    clock_change = autumn.index.date == pd.Timestamp("2026-10-25").date()
    assert clock_change.sum() == 100
    tampered = autumn.copy()
    tampered.loc[clock_change, "demand"] += 10_000

    pd.testing.assert_frame_equal(
        build_features(autumn)[clock_change], build_features(tampered)[clock_change]
    )


@pytest.mark.parametrize("target", list(TARGETS))
def test_walk_forward_predictions_do_not_see_the_future(silver, target):
    """The prediction for day D must not change if D's actual value changes."""
    column = TARGETS[target]["column"]
    last = _last_day_mask(silver)
    tampered = silver.copy()
    tampered.loc[last, column] *= 1.5

    original = walk_forward(silver, build_features(silver, target), n_days=1, target=target)
    changed = walk_forward(tampered, build_features(tampered, target), n_days=1, target=target)
    np.testing.assert_allclose(original["gbm"], changed["gbm"])


def test_spanish_national_holidays_are_flagged():
    idx = pd.DatetimeIndex(["2026-10-12 10:00", "2026-10-13 10:00", "2026-12-25 00:00"],
                           tz="Europe/Madrid")
    assert spanish_holidays(idx).tolist() == [1, 0, 1]


def test_metrics_score_every_model_on_the_same_points():
    results = pd.DataFrame(
        {"actual": [100.0, 100.0, 100.0], "a": [110.0, 90.0, np.nan], "b": [100.0, 100.0, 100.0]}
    )
    table = metrics(results)
    assert table.attrs["n_points"] == 2
    assert table.loc["a", "MAE (MW)"] == 10
    assert table.loc["b", "MAE (MW)"] == 0
    assert table.loc["a", "nMAE (%)"] == 10


def test_conformal_quantile_uses_finite_sample_correction():
    errors = np.arange(1, 10, dtype=float)  # n = 9
    # ceil((9 + 1) * 0.9) / 9 = 1.0 -> the largest error
    assert conformal_quantile(errors, 0.9) == 9
    # ceil((9 + 1) * 0.5) / 9 = 5/9 -> the 5th smallest error
    assert conformal_quantile(errors, 0.5) == 5


def test_conformal_intervals_are_valid(silver):
    calib_days, test_days = 5, 3
    results = walk_forward(silver, build_features(silver), n_days=calib_days + test_days)
    with_intervals = add_conformal_intervals(results, calib_days)

    # Calibration-only days are dropped; every remaining row has an interval.
    assert len(set(with_intervals.index.date)) == test_days
    assert with_intervals[["gbm_lo90", "gbm_hi90"]].notna().all().all()
    assert (with_intervals["gbm_lo90"] <= with_intervals["gbm"]).all()
    assert (with_intervals["gbm_hi90"] >= with_intervals["gbm"]).all()
    # Wider level -> wider interval.
    width80 = with_intervals["gbm_hi80"] - with_intervals["gbm_lo80"]
    width90 = with_intervals["gbm_hi90"] - with_intervals["gbm_lo90"]
    assert (width90 >= width80).all()

    # On well-behaved synthetic data the 90% interval should cover roughly 90%.
    coverage = interval_metrics(with_intervals).loc["90% interval", "Achieved coverage (%)"]
    assert 75 <= coverage <= 100


def test_generation_intervals_are_non_negative_and_vary_by_hour(silver):
    """Solar intervals never go below 0 and are tighter at night than at noon."""
    results = walk_forward(silver, build_features(silver, "solar"), n_days=8, target="solar")
    with_intervals = add_conformal_intervals(results, calib_days=5, nonneg=True)

    assert (with_intervals["gbm"] >= 0).all()
    assert (with_intervals["gbm_lo90"] >= 0).all()
    width = with_intervals["gbm_hi90"] - with_intervals["gbm_lo90"]
    by_hour = width.groupby(with_intervals.index.hour).mean()
    assert by_hour.loc[2] < by_hour.loc[13]


def _shifting_errors(days: int = 90) -> pd.DataFrame:
    """Constant forecast whose errors become 2.5 times larger after day 45."""
    idx = pd.date_range("2026-01-01", periods=days * 96, freq="15min", tz="Europe/Madrid")
    day = np.arange(len(idx)) // 96
    noise = np.random.default_rng(0).normal(0, np.where(day < 45, 100, 250))
    return pd.DataFrame({"actual": 1000 + noise, "gbm": 1000.0}, index=idx)


def test_conformal_quantile_level_zero_means_no_interval():
    assert conformal_quantile(np.arange(1, 10, dtype=float), 0.0) == 0


def test_adaptive_intervals_recover_coverage_after_a_regime_change():
    results = _shifting_errors()
    static = interval_metrics(add_conformal_intervals(results, 28)).loc["90% interval"]
    adaptive = interval_metrics(
        add_conformal_intervals(results, 28, aci_gamma=0.05)
    ).loc["90% interval"]

    worst = "Worst 28-day coverage (%)"
    assert adaptive[worst] > static[worst] + 3
    assert abs(adaptive["Achieved coverage (%)"] - 90) < 2


def test_adaptive_intervals_do_not_use_the_day_they_cover():
    results = _shifting_errors(40)
    last = _last_day_mask(results)
    tampered = results.copy()
    tampered.loc[last, "actual"] += 5000

    bounds = ["gbm_lo90", "gbm_hi90"]
    original = add_conformal_intervals(results, 28, aci_gamma=0.05)
    changed = add_conformal_intervals(tampered, 28, aci_gamma=0.05)
    pd.testing.assert_frame_equal(
        original.loc[_last_day_mask(original), bounds],
        changed.loc[_last_day_mask(changed), bounds],
    )
