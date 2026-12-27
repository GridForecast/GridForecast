"""
Baseline day-ahead forecasts for GridForecast: demand, solar and wind.

Answers one question honestly for each target: how good is a simple,
well-validated model at forecasting it one day ahead, compared with naive rules
and with ENTSO-E's own official forecast?

Targets (choose with --target):
    demand   electricity demand              benchmark: ENTSO-E load forecast (fcst_load)
    solar    solar generation (gen_solar)    benchmark: ENTSO-E solar forecast (fcst_solar)
    wind     onshore wind (gen_wind_onshore) benchmark: ENTSO-E wind forecast
                                             (fcst_wind_onshore)

The model does not start from scratch: it learns to *correct* ENTSO-E's official
forecast (forecast post-processing). It is trained on the residual
actual - official forecast, using recent forecast errors, recent history, the
calendar and other day-ahead forecasts, and its prediction is
official forecast + predicted residual (half of it for demand). Beating the benchmark then means the
correction adds real information. A day without an official forecast is not predicted.

Forecasting setup ("day-ahead"):
    Every day D is forecast in one shot using only data up to the end of D-1.
    So every feature must be known at midnight before D: target lags of at
    least 24 h, ENTSO-E's own errors on past days, the calendar (including national holidays), the day-ahead
    forecasts that ENTSO-E publishes on D-1 and, for demand, the temperature
    forecast made the day before (Open-Meteo, if src/ingest_weather.py was run). (Real market gate closure is around
    noon of D-1; midnight is a slightly optimistic simplification, documented
    here on purpose.)

Models compared, on exactly the same timestamps:
    naive_24h      value at the same time yesterday
    naive_168h     value at the same time one week ago (seasonal naive)
    entsoe         ENTSO-E's official day-ahead forecast for the target
    gbm            gradient boosting (scikit-learn HistGradientBoosting)

Validation: walk-forward with an expanding window. For each of the last
TEST_DAYS days, the GBM is retrained on everything before that day and then
predicts the whole day. No information from the test day leaks into training.

Uncertainty: split conformal prediction, applied sequentially and per hour of
day (Mondrian conformal). The walk-forward also runs over CALIB_DAYS days
*before* the test period. To build the interval for hour h of day D, we take
the GBM's out-of-sample absolute errors at hour h over the CALIB_DAYS days just
before D and use their finite-sample-corrected (1 - alpha) quantile q:
    interval = prediction +/- q   (clipped at 0 for generation)
Calibrating per hour matters: a solar forecast is never wrong at midnight and
very uncertain at noon, and demand is harder at the evening peak than at 4 am.
We report the coverage actually achieved, so a broken promise is visible.

Usage:
    python src/train_baseline.py                         # demand, 28 + 28 days
    python src/train_baseline.py --target solar
    python src/train_baseline.py --target all --test-days 14 --calib-days 21
    python src/train_baseline.py --target all --test-days 365 --refit-every 30 --tag year
        # a full year, all seasons; monthly refits keep it to a couple of minutes

Output: a metrics table on screen and in reports/<target>_metrics.md, plus the
walk-forward predictions in data/gold/<target>_predictions.parquet
(gitignored), which the Streamlit dashboard reads.
"""

import argparse
from datetime import timedelta
from pathlib import Path

import holidays
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

SILVER_DIR = Path("data/silver")
REPORTS_DIR = Path("reports")
GOLD_DIR = Path("data/gold")  # predictions, read by the dashboard
MIN_TRAIN_DAYS = 14   # refuse to fit a model on less history than this
# Chosen on a validation year (2025-10 to 2026-10) that ends before the calibration and
# test days: strong regularization, because residuals are noisy.
GBM_PARAMS = {
    "max_iter": 300, "learning_rate": 0.03, "min_samples_leaf": 100,
    "l2_regularization": 1.0, "early_stopping": False, "random_state": 0,
}
INTERVAL_LEVELS = (0.8, 0.9)   # nominal coverage of the conformal intervals

# column: silver column to forecast; benchmark: ENTSO-E's forecast of it;
# exog: day-ahead forecasts used as features; nonneg: clip predictions at 0.
# correction: share of the predicted residual that is applied. ENTSO-E's demand forecast
# is already very good, so half a correction beats a full one there (validation year,
# MAE: ENTSO-E 392, full 394, half 375 MW).
TARGETS = {
    "demand": {
        "column": "demand",
        "benchmark": "fcst_load",
        "exog": ["fcst_solar", "fcst_wind_onshore", "temp_fcst"],
        "nonneg": False,
        "correction": 0.5,
    },
    "solar": {
        "column": "gen_solar",
        "benchmark": "fcst_solar",
        "exog": ["fcst_solar", "fcst_wind_onshore"],
        "nonneg": True,
        "correction": 1.0,
    },
    "wind": {
        "column": "gen_wind_onshore",
        "benchmark": "fcst_wind_onshore",
        "exog": ["fcst_wind_onshore", "fcst_solar"],
        "nonneg": True,
        "correction": 1.0,
    },
}


def load_silver() -> pd.DataFrame:
    """Load the most recently built silver table."""
    files = sorted(SILVER_DIR.glob("*.parquet"), key=lambda f: f.stat().st_mtime)
    if not files:
        raise SystemExit("No silver table found. Run `python src/build_silver.py` first.")
    df = pd.read_parquet(files[-1])
    print(f"Silver table: {files[-1].name}  ({len(df)} rows)")
    return df


def spanish_holidays(index: pd.DatetimeIndex) -> np.ndarray:
    """1 on Spanish national public holidays, else 0 (regional holidays are ignored)."""
    years = range(index.year.min(), index.year.max() + 1)
    national = holidays.Spain(years=years)
    return np.array([d in national for d in index.date], dtype=int)


def lag(series: pd.Series, hours: int) -> pd.Series:
    """Value `hours` earlier, by timestamp; blank if that is still the forecast day.

    On the 25-hour day in October, t - 24h can fall on the forecast day itself,
    and that value is not known at midnight.
    """
    shifted = series.copy()
    shifted.index = shifted.index + pd.Timedelta(hours=hours)
    known = (series.index - pd.Timedelta(hours=hours)).date < series.index.date
    return shifted.reindex(series.index).where(known)


def build_features(df: pd.DataFrame, target: str = "demand") -> pd.DataFrame:
    """Build features that are all known at midnight before the forecast day.

    Lags are taken by timestamp (t - 24h), not by row position, so gaps in the
    data produce NaN instead of silently shifting values. HistGradientBoosting
    handles NaN natively.
    """
    spec = TARGETS[target]
    y = df[spec["column"]]
    feats = pd.DataFrame(index=df.index)

    for hours in (24, 48, 168):
        feats[f"lag_{hours}h"] = lag(y, hours)

    # Mean of the target over the previous full day (a level indicator).
    daily_mean = y.groupby(y.index.date).mean()
    prev_day = pd.Series([d - timedelta(days=1) for d in df.index.date], index=df.index)
    feats["prev_day_mean"] = prev_day.map(daily_mean).astype(float)

    # The official forecast and how wrong it has been lately (same hour and on average).
    if spec["benchmark"] in df:
        feats["benchmark"] = df[spec["benchmark"]]
        error = y - df[spec["benchmark"]]
        for hours in (24, 48, 168):
            feats[f"error_lag_{hours}h"] = lag(error, hours)
        daily_error = error.groupby(error.index.date).mean()
        weekly_error = daily_error.rolling(7, min_periods=3).mean()
        feats["error_prev_day"] = prev_day.map(daily_error).astype(float)
        feats["error_prev_7d"] = prev_day.map(weekly_error).astype(float)

    # Calendar (local time, Europe/Madrid). Holidays behave like Sundays for demand.
    feats["hour"] = df.index.hour + df.index.minute / 60
    feats["dayofweek"] = df.index.dayofweek
    feats["month"] = df.index.month
    feats["dayofyear"] = df.index.dayofyear
    feats["is_weekend"] = (df.index.dayofweek >= 5).astype(int)
    feats["is_holiday"] = spanish_holidays(df.index)

    # Day-ahead forecasts are published on D-1, so they are fair game.
    for col in spec["exog"]:
        if col in df and col != spec["benchmark"]:
            feats[col] = df[col]
    return feats


def walk_forward(
    df: pd.DataFrame, feats: pd.DataFrame, n_days: int, target: str = "demand",
    refit_every: int = 1,
) -> pd.DataFrame:
    """Expanding-window walk-forward over the last n_days: train on the past, predict the day.

    The model is refitted every `refit_every` days (default: daily). In between, the
    older model is reused, so it still never sees the day it predicts.
    """
    spec = TARGETS[target]
    # Without an official forecast column at all, model the target directly.
    base = df[spec["benchmark"]] if spec["benchmark"] in df else pd.Series(0.0, index=df.index)
    days = pd.Index(sorted(set(df.index[base.notna()].date)))
    if len(days) < MIN_TRAIN_DAYS + n_days:
        raise SystemExit(
            f"Need at least {MIN_TRAIN_DAYS + n_days} days of history, found {len(days)}. "
            "Backfill first, e.g. `python src/ingest.py --start 2024-01-01 --end 2026-12-01`, "
            "or lower --test-days / --calib-days."
        )

    y = df[spec["column"]]
    residual = y - base
    correction = spec["correction"] if spec["benchmark"] in df else 1.0
    preds = []
    for i, day in enumerate(days[-n_days:]):
        train = (df.index.date < day) & residual.notna().to_numpy()
        test = df.index.date == day
        if i % refit_every == 0:
            model = HistGradientBoostingRegressor(**GBM_PARAMS)
            model.fit(feats[train], residual[train])
        pred = base[test].to_numpy() + correction * model.predict(feats[test])
        if spec["nonneg"]:
            pred = np.clip(pred, 0, None)
        preds.append(pd.Series(pred, index=df.index[test]))

    out = pd.DataFrame({"actual": y})
    out["gbm"] = pd.concat(preds)
    out["naive_24h"] = feats["lag_24h"]
    out["naive_168h"] = feats["lag_168h"]
    if spec["benchmark"] in df:
        out["entsoe"] = df[spec["benchmark"]]
    return out.dropna(subset=["gbm"])


def conformal_quantile(abs_errors: np.ndarray, level: float) -> float:
    """Split-conformal half-width: the k-th smallest error, k = ceil((n + 1) * level).

    The +1 is the finite-sample correction that makes the coverage guarantee hold
    exactly; k is capped at n (with very few errors the interval is the largest one).
    """
    n = len(abs_errors)
    if n == 0:
        return np.nan
    if level <= 0:  # adaptive conformal can ask for "no interval at all"
        return 0.0
    k = min(n, int(np.ceil((n + 1) * level)))
    return float(np.sort(abs_errors)[k - 1])


def add_conformal_intervals(
    results: pd.DataFrame, calib_days: int, by_hour: bool = True, nonneg: bool = False,
    aci_gamma: float = 0.0,
) -> pd.DataFrame:
    """Add gbm_lo{XX}/gbm_hi{XX} columns, calibrated on the preceding calib_days days.

    With by_hour=True (default) each hour of the day gets its own half-width,
    calibrated only on errors made at that hour (Mondrian conformal). Only days
    with a full calibration window get intervals; the earlier (calibration-only)
    days are dropped from the returned frame.

    aci_gamma > 0 turns on adaptive conformal inference (Gibbs & Candes, 2021). Each
    (level, hour) keeps its own miss-rate target alpha_t. It starts at the nominal
    1 - level and is updated once a day, when the day's actual values are known:
        alpha_{D+1} = alpha_D + gamma * (alpha - share of day D's points missed)
    The half-width for day D+1 is the (1 - alpha_{D+1}) conformal quantile, so the
    long-run coverage stays on target even when the error level drifts. The interval
    of day D only uses misses up to D-1.
    """
    dates = pd.Series(results.index.date, index=results.index)
    groups = (
        pd.Series(results.index.hour, index=results.index)
        if by_hour else pd.Series(0, index=results.index)
    )
    days = sorted(set(dates))
    abs_err = (results["gbm"] - results["actual"]).abs()
    out = results.copy()
    for level in INTERVAL_LEVELS:
        out[f"gbm_lo{level * 100:.0f}"] = np.nan
        out[f"gbm_hi{level * 100:.0f}"] = np.nan

    alpha_t = {(level, g): 1 - level for level in INTERVAL_LEVELS for g in groups.unique()}
    for i, day in enumerate(days[calib_days:], start=calib_days):
        in_calib = dates.isin(days[i - calib_days:i])
        today = dates == day
        for group in groups[today].unique():
            calib = (in_calib & (groups == group)).to_numpy()
            rows = (today & (groups == group)).to_numpy()
            errors = abs_err[calib].dropna().to_numpy()
            for level in INTERVAL_LEVELS:
                a = alpha_t[(level, group)]
                q = conformal_quantile(errors, float(np.clip(1 - a, 0.0, 1.0)))
                tag = f"{level * 100:.0f}"
                lo = out.loc[rows, "gbm"] - q
                out.loc[rows, f"gbm_lo{tag}"] = lo.clip(lower=0) if nonneg else lo
                out.loc[rows, f"gbm_hi{tag}"] = out.loc[rows, "gbm"] + q
                if aci_gamma > 0:
                    # Update with today's outcome; it is used from tomorrow on.
                    y = out.loc[rows, "actual"]
                    inside = y.between(out.loc[rows, f"gbm_lo{tag}"], out.loc[rows, f"gbm_hi{tag}"])
                    if y.notna().any():
                        missed = float((~inside[y.notna()]).mean())
                        alpha_t[(level, group)] = a + aci_gamma * ((1 - level) - missed)
    return out[dates.isin(days[calib_days:]).to_numpy()]


def interval_metrics(results: pd.DataFrame, window_days: int = 28) -> pd.DataFrame:
    """Achieved coverage (overall and in the worst window) and mean width of each interval.

    A long-run average can hide a month in which the interval broke its promise (as wind
    did in November 2026), so the worst window_days-day coverage is reported too. It is
    NaN when there are fewer scored days than that.
    """
    rows = {}
    for level in INTERVAL_LEVELS:
        tag = f"{level * 100:.0f}"
        valid = results.dropna(subset=["actual", f"gbm_lo{tag}", f"gbm_hi{tag}"])
        lo, hi, y = valid[f"gbm_lo{tag}"], valid[f"gbm_hi{tag}"], valid["actual"]
        inside = (y >= lo) & (y <= hi)
        daily = inside.groupby(valid.index.date).agg(["sum", "count"])
        rolling = daily.rolling(window_days).sum()
        worst = (rolling["sum"] / rolling["count"]).min() * 100
        rows[f"{tag}% interval"] = {
            "Target coverage (%)": level * 100,
            "Achieved coverage (%)": inside.mean() * 100,
            f"Worst {window_days}-day coverage (%)": worst,
            "Mean width (MW)": (hi - lo).mean(),
        }
    return pd.DataFrame(rows).T


def metrics(results: pd.DataFrame) -> pd.DataFrame:
    """MAE, RMSE and nMAE per model, on the timestamps where every model has a value.

    nMAE = MAE / mean(actual). Unlike MAPE it stays meaningful when the actual
    value is zero (solar at night), so it works for every target.
    """
    models = [c for c in results.columns
              if c != "actual" and "_lo" not in c and "_hi" not in c and results[c].notna().any()]
    common = results.dropna(subset=["actual", *models])
    rows = {}
    for m in models:
        err = common[m] - common["actual"]
        rows[m] = {
            "MAE (MW)": err.abs().mean(),
            "RMSE (MW)": np.sqrt((err**2).mean()),
            "nMAE (%)": err.abs().mean() / common["actual"].mean() * 100,
        }
    table = pd.DataFrame(rows).T.sort_values("MAE (MW)")
    table.attrs["n_points"] = len(common)
    return table


def write_report(
    target: str, table: pd.DataFrame, intervals: pd.DataFrame, results: pd.DataFrame,
    test_days: int, calib_days: int, refit_every: int = 1, tag: str = "",
    aci_gamma: float = 0.0,
) -> Path:
    path = REPORTS_DIR / f"{target}_metrics{tag and '_' + tag}.md"
    refit = "before each test day" if refit_every == 1 else f"every {refit_every} days"
    options = f"--target {target} --test-days {test_days} --calib-days {calib_days}"
    if refit_every != 1:
        options += f" --refit-every {refit_every}"
    if aci_gamma:
        options += f" --aci-gamma {aci_gamma}"
    if tag:
        options += f" --tag {tag}"

    def worst_text(value: float) -> str:
        return "n/a" if np.isnan(value) else f"{value:.1f}"  # fewer than 28 scored days

    path.parent.mkdir(parents=True, exist_ok=True)
    start, end = results.index.min(), results.index.max()
    lines = [
        f"# Day-ahead {target} forecast — walk-forward results",
        "",
        (
            f"- Test period: {start:%Y-%m-%d} to {end:%Y-%m-%d} ({test_days} days, "
            f"{table.attrs['n_points']} points scored, same points for every model)"
        ),
        f"- Validation: expanding window, model retrained {refit}",
        (
            "- Intervals: split conformal per hour of day, calibrated on the previous "
            f"{calib_days} days"
            + (f"; adaptive (ACI, gamma = {aci_gamma})" if aci_gamma else "")
        ),
        f"- Generated by `python src/train_baseline.py {options}`",
        "",
        "| Model | MAE (MW) | RMSE (MW) | nMAE (%) |",
        "|---|---:|---:|---:|",
        *(
            f"| {name} | {r['MAE (MW)']:.0f} | {r['RMSE (MW)']:.0f} | {r['nMAE (%)']:.2f} |"
            for name, r in table.iterrows()
        ),
        "",
        "## Prediction intervals (gbm)",
        "",
        (
            "| Interval | Target coverage (%) | Achieved coverage (%) "
            "| Worst 28-day coverage (%) | Mean width (MW) |"
        ),
        "|---|---:|---:|---:|---:|",
        *(
            f"| {name} | {r['Target coverage (%)']:.0f} | {r['Achieved coverage (%)']:.1f} "
            f"| {worst_text(r['Worst 28-day coverage (%)'])} | {r['Mean width (MW)']:.0f} |"
            for name, r in intervals.iterrows()
        ),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def run(
    df: pd.DataFrame, target: str, test_days: int, calib_days: int,
    refit_every: int = 1, tag: str = "", aci_gamma: float = 0.0,
) -> None:
    """Train, score and save one target."""
    spec = TARGETS[target]
    if spec["column"] not in df:
        print(f"Skipping {target}: column {spec['column']} not in the silver table.")
        return
    results = walk_forward(
        df, build_features(df, target), test_days + calib_days, target, refit_every
    )
    results = add_conformal_intervals(results, calib_days, nonneg=spec["nonneg"],
                                      aci_gamma=aci_gamma)
    table = metrics(results)
    intervals = interval_metrics(results)

    print(f"\n=== {target} === walk-forward over {test_days} days, "
          f"{table.attrs['n_points']} points:\n")
    print(table.round(2).to_string())
    print("\nConformal prediction intervals (gbm):\n")
    print(intervals.round(1).to_string())

    report = write_report(
        target, table, intervals, results, test_days, calib_days, refit_every, tag,
        aci_gamma,
    )
    predictions = GOLD_DIR / f"{target}_predictions{tag and '_' + tag}.parquet"
    predictions.parent.mkdir(parents=True, exist_ok=True)
    results.to_parquet(predictions)
    print(f"\nReport saved to: {report}\nPredictions saved to: {predictions}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Walk-forward day-ahead baseline forecasts.")
    parser.add_argument("--target", choices=[*TARGETS, "all"], default="demand",
                        help="what to forecast (default: demand)")
    parser.add_argument("--test-days", type=int, default=28, help="days in the test set")
    parser.add_argument("--calib-days", type=int, default=28,
                        help="days of past out-of-sample errors used to calibrate intervals")
    parser.add_argument("--refit-every", type=int, default=1,
                        help="days between refits (default: 1, retrain daily)")
    parser.add_argument("--tag", default="",
                        help="suffix for the output files, so the default ones are kept")
    parser.add_argument("--aci-gamma", type=float, default=0.0,
                        help="adaptive conformal step size; 0 keeps the static intervals")
    args = parser.parse_args()

    df = load_silver()
    targets = list(TARGETS) if args.target == "all" else [args.target]
    for target in targets:
        run(df, target, args.test_days, args.calib_days, args.refit_every, args.tag,
            args.aci_gamma)


if __name__ == "__main__":
    main()
