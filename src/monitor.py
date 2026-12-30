"""Daily monitoring checks for GridForecast.

Run by hand with ``python src/monitor.py`` or every day from GitHub Actions
(``.github/workflows/monitor.yml``). It reads the walk-forward predictions
written by ``src/train_baseline.py`` (``data/gold/<target>_predictions.parquet``)
and the silver table (``data/silver/*.parquet``) and checks, per target:

  1. Data arrival: how old is the latest silver timestamp?
  2. Error over the last 14 days: our model vs ENTSO-E's official forecast.
  3. Calibration over the last 14 days: coverage of the 80% and 90% intervals,
     based on daily coverage (the share of each day's 96 quarter-hours inside),
     overall and by hour of day, with explicit attention to wind (whose
     intervals undercovered in November).

The daily MAE history is appended to ``data/monitoring/daily_mae.parquet`` so
the "25% above the 90-day median" rule uses a real 90-day reference even when
``--days 14`` is used. Reports are written to
``data/monitoring/report_YYYY-MM-DD.md``. With ``--strict`` the process exits
with code 1 only on RED alerts, so GitHub Actions notifies the team without
firing on informational WATCH notes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

SILVER_DIR = Path("data/silver")
GOLD_DIR = Path("data/gold")
MONITORING_DIR = Path("data/monitoring")
MAE_HISTORY = MONITORING_DIR / "daily_mae.parquet"

TARGETS = ("demand", "solar", "wind")
WINDOW_DAYS = 14
MAX_AGE_HOURS = 26
HISTORY_DAYS = 90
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
    return pd.Series(err.groupby(dates).mean().values, index=pd.to_datetime(sorted(set(dates))))


def read_mae_history(target: str, path: Path | None = None) -> pd.Series:
    """Return the persisted daily MAE series for one target (empty if none)."""
    path = path or MAE_HISTORY
    if not path.exists():
        return pd.Series(dtype=float)
    df = pd.read_parquet(path)
    part = df[df["target"] == target].set_index("date")["mae"]
    return pd.Series(part.values, index=pd.to_datetime(part.index)).sort_index().astype(float)


def save_mae_history(
    target: str, ours: pd.Series, path: Path | None = None
) -> pd.Series:
    """Merge today's daily MAE into the history, keeping the last HISTORY_DAYS days."""
    path = path or MAE_HISTORY
    combined = pd.concat([read_mae_history(target, path), ours])
    combined = combined.groupby(level=0).last().sort_index().tail(HISTORY_DAYS)

    existing = pd.read_parquet(path) if path.exists() else pd.DataFrame(
        columns=["date", "target", "mae"]
    )
    existing = existing[existing["target"] != target]
    fresh = pd.DataFrame(
        {"date": combined.index, "target": target, "mae": combined.values}
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([existing, fresh]).to_parquet(path, index=False)
    return combined


def check_error(
    results: pd.DataFrame,
    window_days: int = WINDOW_DAYS,
    median_history: pd.Series | None = None,
) -> tuple[dict[str, float], list[str]]:
    """Compare rolling 14-day MAE of our model against ENTSO-E's forecast.

    Alerts (see docs/monitoring-design.md):
      - our rolling MAE > ENTSO-E's for 7 days in a row (lost our edge);
      - our rolling MAE > 25% above our own 90-day median (something broke).
      The median comes from ``median_history`` (persisted daily MAE) when
      available, so a 14-day predictions window still has a 90-day reference.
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
    reference = median_history if median_history is not None else ours
    median_90 = reference.tail(HISTORY_DAYS).median()
    if median_90 > 0 and rolling.iloc[-1] > 1.25 * median_90:
        alerts.append(
            f"RED: rolling MAE {rolling.iloc[-1]:.0f} MW is >25% above "
            f"{HISTORY_DAYS}-day median {median_90:.0f} MW"
        )

    stats = {
        "rolling_mae_gbm": float(rolling.iloc[-1]),
        "rolling_mae_entsoe": float(baseline.iloc[-1]),
        "gain_vs_entsoe_pct": float(
            (1 - rolling.iloc[-1] / baseline.iloc[-1]) * 100
        ) if baseline.iloc[-1] else float("nan"),
    }
    return stats, alerts


def _coverage_mask(results: pd.DataFrame, target: str) -> pd.Series:
    """Rows eligible for coverage scoring.

    At night, solar actual is 0 and the conformal lower bound is clipped at 0,
    so those quarters trivially fall inside every interval and inflate coverage.
    Score only daylight quarters (actual > 0) for solar.
    """
    mask = results["actual"].notna()
    if target == "solar":
        mask &= results["actual"] > 0
    return mask


def coverage_by_level(
    results: pd.DataFrame,
    level: int,
    window_days: int = WINDOW_DAYS,
    target: str = "demand",
) -> tuple[float, pd.Series, pd.Series]:
    """Mean daily coverage, per-day coverage and per-hour coverage over the window."""
    lo, hi = f"gbm_lo{level}", f"gbm_hi{level}"
    dates = pd.Series(results.index.date, index=results.index)
    eligible = (
        dates.isin(set(sorted(set(dates))[-window_days:]))
        & _coverage_mask(results, target)
        & results[lo].notna()
        & results[hi].notna()
    )
    window = results[eligible]
    inside = ((window["actual"] >= window[lo]) & (window["actual"] <= window[hi])).astype(float)
    daily_cov = inside.groupby(dates[inside.index]).mean()
    hourly = inside.groupby(window.index.hour).mean()
    # Quarter-hours inside a day are correlated: average the daily coverages.
    return float(daily_cov.mean()), daily_cov, hourly


def check_coverage(
    results: pd.DataFrame, target: str, window_days: int = WINDOW_DAYS
) -> tuple[dict[str, float], list[str]]:
    """Alarm if mean daily coverage of the 80% or 90% interval leaves its band.

    Wind gets an extra informational WATCH when close to the lower bound,
    because its November intervals undercovered by 5.7-6.6 points.
    """
    stats: dict[str, float] = {}
    alerts: list[str] = []
    for level, (low, high) in COVERAGE_BANDS.items():
        lo, hi = f"gbm_lo{level}", f"gbm_hi{level}"
        if lo not in results or hi not in results:
            alerts.append(f"RED: {lo}/{hi} columns missing from predictions")
            continue
        cov, daily_cov, hourly = coverage_by_level(results, level, window_days, target)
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
            if f"coverage_{level}" in stats and low <= stats[f"coverage_{level}"] < low + 3:
                alerts.append(
                    f"WATCH: wind {level}% interval is close to the lower bound "
                    "(November undercoverage recurrence)"
                )
    return stats, alerts


def monitor_target(
    target: str,
    results: pd.DataFrame,
    window_days: int = WINDOW_DAYS,
    median_history: pd.Series | None = None,
) -> tuple[dict[str, float], list[str]]:
    """Run error and coverage checks for a single target."""
    stats, alerts = check_error(results, window_days, median_history)
    cov_stats, cov_alerts = check_coverage(results, target, window_days)
    return {**stats, **cov_stats}, alerts + cov_alerts


def load_predictions(target: str, tag: str = "") -> pd.DataFrame:
    """Load the gold predictions file for one target."""
    suffix = f"_{tag}" if tag else ""
    path = GOLD_DIR / f"{target}_predictions{suffix}.parquet"
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run src/train_baseline.py first.")
    return pd.read_parquet(path)


def red_alerts(alerts: list[str]) -> list[str]:
    """Only RED alerts fail the scheduled job; WATCH notes are informational."""
    return [a for a in alerts if a.startswith("RED")]


def main() -> None:
    parser = argparse.ArgumentParser(description="Daily GridForecast monitoring checks.")
    parser.add_argument("--targets", nargs="+", choices=TARGETS, default=list(TARGETS))
    parser.add_argument("--tag", default="", help="suffix used by train_baseline.py --tag")
    parser.add_argument("--days", type=int, default=WINDOW_DAYS, help="rolling window in days")
    parser.add_argument("--strict", action="store_true", help="exit 1 when a RED alert fires")
    args = parser.parse_args()

    now = pd.Timestamp.now(tz="Europe/Madrid")
    lines = [f"# GridForecast daily monitoring — {now:%Y-%m-%d %H:%M %Z}", ""]
    alerts = check_data_arrival(latest_silver(), now)
    lines.append("## Data arrival")
    lines += [f"- {a}" for a in alerts] or ["- OK: fresh demand data available"]
    lines.append("")

    for target in args.targets:
        results = load_predictions(target, args.tag)
        common = results.dropna(subset=["actual", "gbm", "entsoe"])
        history = save_mae_history(target, daily_mae(common, "gbm"))
        stats, target_alerts = monitor_target(
            target, results, args.days, median_history=history
        )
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

    red = red_alerts(alerts)
    if red and args.strict:
        raise SystemExit(f"{len(red)} red monitoring alert(s) fired")


if __name__ == "__main__":
    main()
