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

Uncertainty: split conformal prediction, applied sequentially. The walk-forward
also runs over CALIB_DAYS days *before* the test period. To build the interval
for day D, we take the GBM's out-of-sample absolute errors on the CALIB_DAYS
days just before D and use their (1 - alpha) quantile as the half-width:
    interval = prediction +/- q
If errors are exchangeable, the interval contains the real value at least
(1 - alpha) of the time. We report the coverage actually achieved, so a broken
promise is visible instead of assumed away.

Usage:
    python src/train_baseline.py                 # 28 test days, 28 calibration days
    python src/train_baseline.py --test-days 14 --calib-days 21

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
INTERVAL_LEVELS = (0.8, 0.9)   # nominal coverage of the conformal intervals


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


def walk_forward(df: pd.DataFrame, feats: pd.DataFrame, n_days: int) -> pd.DataFrame:
    """Expanding-window walk-forward over the last n_days: retrain before each day, predict it."""
    days = pd.Index(sorted(set(df.index.date)))
    if len(days) < MIN_TRAIN_DAYS + n_days:
        raise SystemExit(
            f"Need at least {MIN_TRAIN_DAYS + n_days} days of history, found {len(days)}. "
            "Backfill first, e.g. `python src/ingest.py --start 2024-01-01 --end 2026-12-01`, "
            "or lower --test-days / --calib-days."
        )

    y = df[TARGET]
    preds = []
    for day in days[-n_days:]:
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


def conformal_quantile(abs_errors: np.ndarray, level: float) -> float:
    """Split-conformal half-width: the k-th smallest error, k = ceil((n + 1) * level).

    The +1 is the finite-sample correction that makes the coverage guarantee hold
    exactly; k is capped at n (with very few errors the interval is the largest one).
    """
    n = len(abs_errors)
    k = min(n, int(np.ceil((n + 1) * level)))
    return float(np.sort(abs_errors)[k - 1])


def add_conformal_intervals(results: pd.DataFrame, calib_days: int) -> pd.DataFrame:
    """Add gbm_lo{XX}/gbm_hi{XX} columns, calibrated on the preceding calib_days days.

    Only days with a full calibration window get intervals; the earlier
    (calibration-only) days are dropped from the returned frame.
    """
    dates = pd.Series(results.index.date, index=results.index)
    days = sorted(set(dates))
    abs_err = (results["gbm"] - results["actual"]).abs()
    out = results.copy()
    for level in INTERVAL_LEVELS:
        out[f"gbm_lo{level * 100:.0f}"] = np.nan
        out[f"gbm_hi{level * 100:.0f}"] = np.nan

    for i, day in enumerate(days[calib_days:], start=calib_days):
        calib = dates.isin(days[i - calib_days:i]).to_numpy()
        errors = abs_err[calib].dropna().to_numpy()
        today = (dates == day).to_numpy()
        for level in INTERVAL_LEVELS:
            q = conformal_quantile(errors, level)
            tag = f"{level * 100:.0f}"
            out.loc[today, f"gbm_lo{tag}"] = out.loc[today, "gbm"] - q
            out.loc[today, f"gbm_hi{tag}"] = out.loc[today, "gbm"] + q
    return out[dates.isin(days[calib_days:]).to_numpy()]


def interval_metrics(results: pd.DataFrame) -> pd.DataFrame:
    """Achieved coverage and mean width of each conformal interval."""
    rows = {}
    for level in INTERVAL_LEVELS:
        tag = f"{level * 100:.0f}"
        lo, hi, y = results[f"gbm_lo{tag}"], results[f"gbm_hi{tag}"], results["actual"]
        rows[f"{tag}% interval"] = {
            "Target coverage (%)": level * 100,
            "Achieved coverage (%)": ((y >= lo) & (y <= hi)).mean() * 100,
            "Mean width (MW)": (hi - lo).mean(),
        }
    return pd.DataFrame(rows).T


def metrics(results: pd.DataFrame) -> pd.DataFrame:
    """MAE, RMSE and MAPE per model, on the timestamps where every model has a value."""
    models = [c for c in results.columns
              if c != "actual" and "_lo" not in c and "_hi" not in c and results[c].notna().any()]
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


def write_report(
    table: pd.DataFrame, intervals: pd.DataFrame, results: pd.DataFrame, test_days: int
) -> None:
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
        "## Prediction intervals (gbm, split conformal)",
        "",
        "| Interval | Target coverage (%) | Achieved coverage (%) | Mean width (MW) |",
        "|---|---:|---:|---:|",
        *(
            f"| {name} | {r['Target coverage (%)']:.0f} | {r['Achieved coverage (%)']:.1f} "
            f"| {r['Mean width (MW)']:.0f} |"
            for name, r in intervals.iterrows()
        ),
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Walk-forward baseline demand forecast.")
    parser.add_argument("--test-days", type=int, default=28, help="days in the test set")
    parser.add_argument("--calib-days", type=int, default=28,
                        help="days of past out-of-sample errors used to calibrate intervals")
    args = parser.parse_args()

    df = load_silver()
    results = walk_forward(df, build_features(df), args.test_days + args.calib_days)
    results = add_conformal_intervals(results, args.calib_days)
    table = metrics(results)
    intervals = interval_metrics(results)

    print(f"\nWalk-forward over {args.test_days} days, {table.attrs['n_points']} points:\n")
    print(table.round(2).to_string())
    print("\nConformal prediction intervals (gbm):\n")
    print(intervals.round(1).to_string())
    write_report(table, intervals, results, args.test_days)
    PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_parquet(PREDICTIONS_PATH)
    print(f"\nReport saved to: {REPORT_PATH}")
    print(f"Predictions saved to: {PREDICTIONS_PATH}")


if __name__ == "__main__":
    main()
