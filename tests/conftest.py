"""Shared test setup: make src/ importable and provide a small synthetic silver table."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture
def silver() -> pd.DataFrame:
    """35 days of synthetic 15-min demand, solar and wind, with seasonality and noise.

    Shaped like the real silver table (Europe/Madrid index, demand + fcst_* columns),
    so the modeling code can be tested in CI without ENTSO-E access or real data.
    """
    idx = pd.date_range("2026-03-01", periods=35 * 96, freq="15min", tz="Europe/Madrid")
    rng = np.random.default_rng(42)
    hour = idx.hour + idx.minute / 60
    demand = (
        27000
        + 4000 * np.sin((hour - 8) / 24 * 2 * np.pi)
        - 3000 * (idx.dayofweek >= 5)
        + rng.normal(0, 400, len(idx))
    )
    solar = np.clip(5000 * np.sin((hour - 7) / 12 * np.pi), 0, None)
    df = pd.DataFrame(
        {
            "demand": demand,
            "gen_solar": solar * rng.uniform(0.6, 1.0, len(idx)),
            "gen_wind_onshore": rng.uniform(2000, 9000, len(idx)),
            "fcst_solar": solar,
            "fcst_wind_onshore": rng.uniform(2000, 9000, len(idx)),
            "fcst_load": demand + rng.normal(0, 500, len(idx)),
        },
        index=idx,
    )
    df.index.name = "timestamp"
    return df
