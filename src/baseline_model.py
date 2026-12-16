"""
Modelo baseline de demanda para GridForecast.

Implementa un pronóstico naïve estacional: la demanda esperada para una
hora dada es el valor observado en la misma hora del día anterior
(persistencia diaria). Sirve como referencia mínima antes de modelos más
complejos y como contrato para los tests de CI.

Regla crítica: nunca usa información futura. Para predecir en el timestamp
t solo consulta datos estrictamente anteriores (t - lag_hours).
"""

from __future__ import annotations

import pandas as pd


class BaselineModel:
    """Pronóstico baseline por persistencia estacional diaria.

    Para cada timestamp de predicción t, devuelve el valor real observado
    en t - lag_hours (misma hora, día anterior por defecto).
    """

    def __init__(self, lag_hours: int = 24) -> None:
        self.lag_hours = lag_hours
        self._history: pd.Series | None = None

    def fit(self, series: pd.Series) -> "BaselineModel":
        """Guarda la serie histórica usada como referencia."""
        self._history = series.sort_index().astype(float)
        return self

    def predict(self, index: pd.DatetimeIndex) -> pd.Series:
        """Predice para cada timestamp de ``index`` usando t - lag_hours.

        Devuelve NaN para cualquier punto cuyo valor de referencia
        (t - lag_hours) quede fuera del rango histórico, marcando así
        explícitamente los casos out-of-sample sin datos.
        """
        if self._history is None:
            raise ValueError("El modelo no ha sido ajustado. Llame a fit() primero.")

        history = self._history
        predictions = []

        for ts in index:
            target = ts - pd.Timedelta(hours=self.lag_hours)
            if target in history.index:
                predictions.append(history.loc[target])
            else:
                predictions.append(float("nan"))

        return pd.Series(predictions, index=index, name="baseline_pred")
