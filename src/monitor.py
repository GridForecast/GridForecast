"""Daily monitoring checks for GridForecast.

Run by hand with ``python src/monitor.py`` or every day from GitHub Actions
(``.github/workflows/monitor.yml``). It reads the walk-forward predictions
written by ``src/train_baseline.py`` (``data/gold/<target>_predictions.parquet``)
and the silver table (``data/silver/*.parquet``) and checks, per target:

  1. Data arrival: how old is the latest silver timestamp?
  2. Error over the last 14 days: our model vs ENTSO-E's official forecast.
  3. Calibration over the last 14 days: coverage of the 80% and 90% intervals,
     overall and by hour of day, with explicit attention to wind (whose
     intervals undercovered in November).

Alerts are printed and written to ``data/monitoring/report.md``. With
``--strict`` (the default in the scheduled job) the process exits with code 1
when any red alert fires, so GitHub Actions notifies the team.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

SILVER_DIR = Path("data/silver")
GOLD_DIR = Path("data/gold")
MONITORING_DIR = Path("data/monitoring")

TARGETS = ("demand", "solar", "wind")
WINDOW_DAYS = 14
MAX_AGE_HOURS = 26
# Fixed coverage bands (see docs/monitoring-design.md).
COVERAGE_BANDS = {80: (75.0, 85.0), 90: (85.0, 95.0)}


def latest_silver() -> pd.DataFrame | None:
    """Load the most recently modified silver table, if any."""
    files = sorted(SILVER_DIR.glob("*.parquet"), key=lambda f: f.stat().st_mtime)
    return pd.read_parquet(files[-1]) if files else None


def check_data_arrival(silver: pd.DataFrame | None, now: pd.Timestamp) -> list[str]:
    """Alert if the latest actual demand timestamp is older than MAX_AGE_HOURS."""
    if silver is None or "demand" not in silver:
        return ["RED: no silver table with demand found (run src/build_silver.py)"]
    last = pd.Timestamp(silver.index.max())
    age_hours = (now - last).total_seconds() / 3600
    if age_hours > MAX_AGE_HOURS:
        return [f"RED: latest demand data is {age_hours:.1f} h old (> {MAX_AGE_HOURS} h)"]
    return []


def daily_mae(results: pd.DataFrame, column: str) -> pd.Series:
    """Mean absolute error per calendar day for one model column."""
    err = (results[column] - results["actual"]).abs()
    dates = pd.Series(results.index.date, index=results.index)
    return err.groupby(dates).mean()


def check_error(
    results: pd.DataFrame, window_days: int = WINDOW_DAYS
) -> tuple[dict[str, float], list[str]]:
    """Compare rolling 14-day MAE of our model against ENTSO-E's forecast.

    Alerts (see docs/monitoring-design.md):
      - our rolling MAE > ENTSO-E's for 7 days in a row (lost our edge);
      - our rolling MAE > 25% above our own 90-day median (something broke).
    """
    if "gbm" not in results or "entsoe" not in results:
        return {}, ["RED: gbm or entsoe column missing from predictions"]

    common = results.dropna(subset=["actual", "gbm", "entsoe"])
    ours = daily_mae(common, "gbm")
    theirs = daily_mae(common, "entsoe")
    if len(ours) < 2:
        return {}, ["RED: not enough days to score the error"]

    rolling = ours.rolling(window_days, min_periods=min(3, window_days)).mean()
    baseline = theirs.rolling(window_days, min_periods=min(3, window_days)).mean()
    last_7 = (rolling > baseline).tail(7)
    alerts = []
    if len(last_7) == 7 and last_7.all():
        alerts.append(
            "RED: our rolling MAE has been above ENTSO-E for 7 consecutive days"
        )
    median_90 = ours.tail(90).median()
    if median_90 > 0 and rolling.iloc[-1] > 1.25 * median_90:
        alerts.append(
            f"RED: rolling MAE {rolling.iloc[-1]:.0f} MW is >25% above "
            f"90-day median {median_90:.0f} MW"
        )

    stats = {
        "rolling_mae_gbm": float(rolling.iloc[-1]),
        "rolling_mae_entsoe": float(baseline.iloc[-1]),
        "gain_vs_entsoe_pct": float(
            (1 - rolling.iloc[-1] / baseline.iloc[-1]) * 100
        ) if baseline.iloc[-1] else float("nan"),
    }
    return stats, alerts


def coverage_by_level(
    results: pd.DataFrame, level: int, window_days: int = WINDOW_DAYS
) -> tuple[float, pd.Series, pd.Series]:
    """Coverage over the last ``window_days`` days, overall and by hour of day."""
    lo, hi = f"gbm_lo{level}", f"gbm_hi{level}"
    dates = pd.Series(results.index.date, index=results.index)
    last_days = set(sorted(set(dates))[-window_days:])
    window = results[dates.isin(last_days) & results["actual"].notna() & results[lo].notna() & results[hi].notna()]
    inside = ((window["actual"] >= window[lo]) & (window["actual"] <= window[hi])).astype(float)
    hourly = inside.groupby(window.index.hour).mean()
    return float(inside.mean()), inside.groupby(dates[inside.index]).mean(), hourly


def check_coverage(
    results: pd.DataFrame, target: str, window_days: int = WINDOW_DAYS
) -> tuple[dict[str, float], list[str]]:
    """Alarm if 80% or 90% interval coverage leaves its fixed band.

    Quarter-hours inside a day are correlated, so we also report daily coverage
    and per-hour coverage; wind gets an explicit note because its November
    intervals undercovered by 5.7-6.6 points.
    """
    stats: dict[str, float] = {}
    alerts: list[str] = []
    for level, (low, high) in COVERAGE_BANDS.items():
        lo, hi = f"gbm_lo{level}", f"gbm_hi{level}"
        if lo not in results or hi not in results:
            alerts.append(f"RED: {lo}/{hi} columns missing from predictions")
            continue
        cov, daily_cov, hourly = coverage_by_level(results, level, window_days)
        stats[f"coverage_{level}"] = cov * 100
        stats[f"daily_coverage_min_{level}"] = float(daily_cov.min()) * 100
        stats[f"hourly_coverage_min_{level}"] = float(hourly.min()) * 100
        if not (low <= cov * 100 <= high):
            alerts.append(
                f"RED: {target} {level}% interval coverage {cov * 100:.1f}% "
                f"outside [{low:.0f}%, {high:.0f}%]"
            )
    if target == "wind":
        for level, (low, _) in COVERAGE_BANDS.items():
            if f"coverage_{level}" in stats and stats[f"coverage_{level}"] < low + 3:
                alerts.append(
                    f"WATCH: wind {level}% interval is close to or below the "
                    "lower bound (November undercoverage recurrence)"
                )
    return stats, alerts


def monitor_target(
    target: str, results: pd.DataFrame, window_days: int = WINDOW_DAYS
) -> tuple[dict[str, float], list[str]]:
    """Run error and coverage checks for a single target."""
    stats, alerts = check_error(results, window_days)
    cov_stats, cov_alerts = check_coverage(results, target, window_days)
    return {**stats, **cov_stats}, alerts + cov_alerts


def load_predictions(target: str, tag: str = "") -> pd.DataFrame:
    """Load the gold predictions file for one target."""
    suffix = f"_{tag}" if tag else ""
    path = GOLD_DIR / f"{target}_predictions{suffix}.parquet"
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run src/train_baseline.py first.")
    return pd.read_parquet(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Daily GridForecast monitoring checks.")
    parser.add_argument("--targets", nargs="+", choices=TARGETS, default=list(TARGETS))
    parser.add_argument("--tag", default="", help="suffix used by train_baseline.py --tag")
    parser.add_argument("--days", type=int, default=WINDOW_DAYS, help="rolling window in days")
    parser.add_argument("--strict", action="store_true", help="exit 1 when an alert fires")
    args = parser.parse_args()

    now = pd.Timestamp.now(tz="Europe/Madrid")
    lines = [f"# GridForecast daily monitoring — {now:%Y-%m-%d %H:%M %Z}", ""]
    alerts = check_data_arrival(latest_silver(), now)
    lines.append("## Data arrival")
    lines += [f"- {a}" for a in alerts] or ["- OK: fresh demand data available"]
    lines.append("")

    for target in args.targets:
        results = load_predictions(target, args.tag)
        stats, target_alerts = monitor_target(target, results, args.days)
        alerts.extend(target_alerts)
        lines.append(f"## {target} (last {args.days} days)")
        for key, value in stats.items():
            lines.append(f"- {key}: {value:.1f}")
        lines += [f"- {a}" for a in target_alerts] or ["- OK: no alerts"]
        lines.append("")

    MONITORING_DIR.mkdir(parents=True, exist_ok=True)
    report = MONITORING_DIR / f"report_{now:%Y-%m-%d}.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nReport saved to: {report}")

    if alerts and args.strict:
        raise SystemExit(f"{len(alerts)} monitoring alert(s) fired")


if __name__ == "__main__":
    main()
