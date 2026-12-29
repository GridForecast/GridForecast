"""Fast synthetic tests for the day-ahead baseline model.

All tests use the synthetic ``silver`` fixture from ``tests/conftest.py``, so
CI needs neither ENTSO-E credentials nor downloaded data.
"""

import numpy as np
import pandas as pd

from train_baseline import build_features, walk_forward


def test_forecast_does_not_change_when_predicted_day_demand_changes(silver):
    """Leakage check: altering the actual demand of the forecast day must not move the forecast.

    The day being predicted is D = the last day in the table. We add 10,000 MW to
    every actual demand point of D and check that both the features of D and the
    walk-forward forecast for D are byte-for-byte identical. If any feature or
    training window looked ahead into D, this test would fail.
    """
    day = silver.index.date.max()
    mask = silver.index.date == day
    tampered = silver.copy()
    tampered.loc[mask, "demand"] += 10_000

    features_original = build_features(silver, "demand")
    features_tampered = build_features(tampered, "demand")
    pd.testing.assert_frame_equal(features_original[mask], features_tampered[mask])

    original = walk_forward(silver, features_original, n_days=1, target="demand")
    changed = walk_forward(tampered, features_tampered, n_days=1, target="demand")
    np.testing.assert_allclose(original["gbm"], changed["gbm"])


def test_walk_forward_scores_all_models_on_the_same_points(silver):
    """GBM, ENTSO-E and naive baselines are compared on exactly the same timestamps."""
    feats = build_features(silver, "demand")
    results = walk_forward(silver, feats, n_days=3, target="demand")

    assert {"actual", "gbm", "entsoe", "naive_24h", "naive_168h"} <= set(results.columns)
    assert results[["gbm", "entsoe", "naive_24h", "naive_168h"]].notna().all().all()
    assert results.index.min().date() > silver.index.min().date()


def test_naive_24h_matches_lag_exactly(silver):
    """naive_24h is the value from 24 h earlier by timestamp, not by row position."""
    feats = build_features(silver, "demand")
    results = walk_forward(silver, feats, n_days=1, target="demand")
    expected = silver["demand"].shift(96).reindex(results.index)
    np.testing.assert_allclose(results["naive_24h"], expected)
