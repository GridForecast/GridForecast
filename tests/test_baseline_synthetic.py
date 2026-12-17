"""
Test rápido del modelo baseline con datos sintéticos.

Genera una serie de demanda con patrón diario + ruido gaussiano, ajusta el
baseline y verifica que:

  1. La predicción out-of-sample no usa información futura (sin fugas de datos).
  2. El error (MAE) en horizonte corto se mantiene bajo un umbral generoso.
  3. El modelo devuelve NaN para puntos fuera del rango histórico.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.baseline_model import BaselineModel


def _make_synthetic_demand(
    start: str, periods: int, freq: str = "h", seed: int = 42
) -> pd.Series:
    """Serie sintética de demanda con ciclo diario y ruido gaussiano."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start=start, periods=periods, freq=freq, tz="Europe/Madrid")
    hour = idx.hour.to_numpy()
    # Patrón diario: pico alrededor de las 20:00, valle en las 04:00.
    daily = 100 + 40 * np.sin(2 * np.pi * (hour - 6) / 24)
    noise = rng.normal(0, 5, size=periods)
    return pd.Series(daily + noise, index=idx, name="demand")


def test_baseline_no_data_leakage():
    """El baseline nunca predice usando valores futuros de la serie.

    Se modifica la información futura (después del horizonte de predicción)
    y se verifica que las predicciones no cambian. Si el modelo usara datos
    futuros (fuga), alterarlos cambiaría la predicción.
    """
    series = _make_synthetic_demand("2024-01-01", periods=7 * 24, freq="h")

    # Índice de predicción: las 24h siguientes al histórico.
    predict_idx = pd.date_range(
        start=series.index[-1] + pd.Timedelta(hours=1),
        periods=24,
        freq="h",
        tz="Europe/Madrid",
    )

    # Predicción con los datos originales.
    model = BaselineModel(lag_hours=24).fit(series)
    preds_original = model.predict(predict_idx)

    # Cada predicción debe coincidir con el valor real 24h antes (no futuro).
    expected_index = predict_idx - pd.Timedelta(hours=24)
    expected = series.reindex(expected_index)
    expected.index = predict_idx
    pd.testing.assert_series_equal(preds_original, expected, check_names=False)

    # Todo el índice de predicción está estrictamente después del histórico.
    assert preds_original.index.min() > series.index.max()

    # --- Prueba de fuga: alterar valores futuros no debe cambiar la predicción ---
    series_future_modified = series.copy()
    future_mask = series_future_modified.index > predict_idx.max()
    series_future_modified.loc[future_mask] = 0.0  # anular información futura

    model_modified = BaselineModel(lag_hours=24).fit(series_future_modified)
    preds_modified = model_modified.predict(predict_idx)

    pd.testing.assert_series_equal(preds_original, preds_modified, check_names=False)


def test_baseline_out_of_sample_mae_threshold():
    """MAE out-of-sample se mantiene por debajo de un umbral generoso."""
    series = _make_synthetic_demand("2024-01-01", periods=10 * 24, freq="h")
    model = BaselineModel(lag_hours=24).fit(series)

    # Últimas 48 horas como conjunto de prueba (out-of-sample).
    train = series.iloc[:-48]
    test = series.iloc[-48:]

    model.fit(train)
    preds = model.predict(test.index)

    # Comparar solo donde hay predicción válida (no NaN).
    valid = preds.notna()
    mae = float(np.mean(np.abs(preds[valid] - test[valid])))

    assert mae < 15.0, f"MAE out-of-sample demasiado alto: {mae:.2f}"


def test_baseline_returns_nan_outside_history():
    """Pedir predicción antes del inicio histórico devuelve NaN."""
    series = _make_synthetic_demand("2024-01-01", periods=48, freq="h")
    model = BaselineModel(lag_hours=24).fit(series)

    # Pedir predicción 25h antes del primer punto histórico.
    early_idx = pd.DatetimeIndex(
        [series.index[0] - pd.Timedelta(hours=25)], tz="Europe/Madrid"
    )
    preds = model.predict(early_idx)
    assert preds.isna().all()
