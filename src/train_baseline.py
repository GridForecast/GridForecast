"""
Baseline day-ahead demand forecast for GridForecast.

Answers one question honestly: how good is a simple, well-validated model at
forecasting Spanish electricity demand one day ahead, compared with naive
rules and with ENTSO-E's own official forecast?

Forecasting setup ("day-ahead"):
    Every day D is forecast in one shot using only data up to the end of D-1.
    So every feature must be known at midnight before D: demand lags of at
    least 24 h, the calendar, and the day-ahead wind/solar forecasts that
    ENTSO-E publishes on D-1. (Real market gate closure is around noon of D-1;
    midnight is a slightly optimistic simplification, documented here on
    purpose.)

Models compared, on exactly the same timestamps:
    naive_24h      demand at the same time yesterday
    naive_168h     demand at the same time one week ago (seasonal naive)
    entsoe         ENTSO-E's official day-ahead load forecast (fcst_load),
                   if the load_forecast feed has been ingested
    gbm            gradient boosting (scikit-learn HistGradientBoosting) on
                   lag + calendar + wind/solar-forecast features

Validation: walk-forward with an expanding window. For each of the last
TEST_DAYS days, the GBM is retrained on everything before that day and then
predicts the whole day. No information from the test day leaks into training.

Usage:
    python src/train_baseline.py                 # last 28 days as test set
    python src/train_baseline.py --test-days 14

Output: a metrics table on screen and in reports/baseline_metrics.md, plus the
walk-forward predictions in data/gold/baseline_predictions.parquet (gitignored),
which the Streamlit dashboard reads.
"""

import argparse
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

SILVER_DIR = Path("data/silver")
REPORT_PATH = Path("reports/baseline_metrics.md")
PREDICTIONS_PATH = Path("data/gold/baseline_predictions.parquet")  # read by the dashboard
TARGET = "demand"
MIN_TRAIN_DAYS = 14   # refuse to fit a model on less history than this


def load_silver() -> pd.DataFrame:
    """Load the most recently built silver table."""
    files = sorted(SILVER_DIR.glob("*.parquet"), key=lambda f: f.stat().st_mtime)
    if not files:
        raise SystemExit("No silver table found. Run `python src/build_silver.py` first.")
    df = pd.read_parquet(files[-1])
    print(f"Silver table: {files[-1].name}  ({len(df)} rows)")
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build features that are all known at midnight before the forecast day.

    Lags are taken by timestamp (t - 24h), not by row position, so gaps in the
    data produce NaN instead of silently shifting values. HistGradientBoosting
    handles NaN natively.
    """
    y = df[TARGET]
    feats = pd.DataFrame(index=df.index)

    for hours in (24, 48, 168):
        lagged = y.copy()
        lagged.index = lagged.index + pd.Timedelta(hours=hours)
        feats[f"lag_{hours}h"] = lagged.reindex(df.index)

    # Mean demand over the previous full day (a level indicator).
    daily_mean = y.groupby(y.index.date).mean()
    prev_day = pd.Series([d - timedelta(days=1) for d in df.index.date], index=df.index)
    feats["prev_day_mean"] = prev_day.map(daily_mean).astype(float)

    # Calendar (local time, Europe/Madrid).
    feats["hour"] = df.index.hour + df.index.minute / 60
    feats["dayofweek"] = df.index.dayofweek
    feats["month"] = df.index.month
    feats["is_weekend"] = (df.index.dayofweek >= 5).astype(int)

    # Day-ahead wind/solar forecasts are published on D-1, so they are fair game.
    for col in ("fcst_solar", "fcst_wind_onshore"):
        if col in df:
            feats[col] = df[col]
    return feats


def walk_forward(df: pd.DataFrame, feats: pd.DataFrame, test_days: int) -> pd.DataFrame:
    """Expanding-window walk-forward: retrain before each test day, predict that day."""
    days = pd.Index(sorted(set(df.index.date)))
    if len(days) < MIN_TRAIN_DAYS + test_days:
        raise SystemExit(
            f"Need at least {MIN_TRAIN_DAYS + test_days} days of history, found {len(days)}. "
            "Backfill first, e.g. `python src/ingest.py --start 2024-01-01 --end 2026-12-01`, "
            "or lower --test-days."
        )

    y = df[TARGET]
    preds = []
    for day in days[-test_days:]:
        train = df.index.date < day
        test = df.index.date == day
        model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0)
        model.fit(feats[train], y[train])
        preds.append(pd.Series(model.predict(feats[test]), index=df.index[test]))

    out = pd.DataFrame({"actual": y})
    out["gbm"] = pd.concat(preds)
    out["naive_24h"] = feats["lag_24h"]
    out["naive_168h"] = feats["lag_168h"]
    if "fcst_load" in df:
        out["entsoe"] = df["fcst_load"]
    return out.dropna(subset=["gbm"])


def metrics(results: pd.DataFrame) -> pd.DataFrame:
    """MAE, RMSE and MAPE per model, on the timestamps where every model has a value."""
    models = [c for c in results.columns if c != "actual" and results[c].notna().any()]
    common = results.dropna(subset=["actual", *models])
    rows = {}
    for m in models:
        err = common[m] - common["actual"]
        rows[m] = {
            "MAE (MW)": err.abs().mean(),
            "RMSE (MW)": np.sqrt((err**2).mean()),
            "MAPE (%)": (err.abs() / common["actual"]).mean() * 100,
        }
    table = pd.DataFrame(rows).T.sort_values("MAE (MW)")
    table.attrs["n_points"] = len(common)
    return table


def write_report(table: pd.DataFrame, results: pd.DataFrame, test_days: int) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    start, end = results.index.min(), results.index.max()
    lines = [
        "# Baseline day-ahead demand forecast — walk-forward results",
        "",
        (
            f"- Test period: {start:%Y-%m-%d} to {end:%Y-%m-%d} ({test_days} days, "
            f"{table.attrs['n_points']} points scored, same points for every model)"
        ),
        "- Validation: expanding window, model retrained before each test day",
        "- Generated by `python src/train_baseline.py`",
        "",
        "| Model | MAE (MW) | RMSE (MW) | MAPE (%) |",
        "|---|---:|---:|---:|",
        *(
            f"| {name} | {r['MAE (MW)']:.0f} | {r['RMSE (MW)']:.0f} | {r['MAPE (%)']:.2f} |"
            for name, r in table.iterrows()
        ),
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Walk-forward baseline demand forecast.")
    parser.add_argument("--test-days", type=int, default=28, help="days in the test set")
    args = parser.parse_args()

    df = load_silver()
    results = walk_forward(df, build_features(df), args.test_days)
    table = metrics(results)

    print(f"\nWalk-forward over {args.test_days} days, {table.attrs['n_points']} points:\n")
    print(table.round(2).to_string())
    write_report(table, results, args.test_days)
    PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_parquet(PREDICTIONS_PATH)
    print(f"\nReport saved to: {REPORT_PATH}")
    print(f"Predictions saved to: {PREDICTIONS_PATH}")


if __name__ == "__main__":
    main()
