"""
GridForecast dashboard.

Compares, for Spain, our day-ahead forecasts (demand, solar, wind) with what
actually happened and with ENTSO-E's official forecast. Every number on screen
is computed from the walk-forward predictions of src/train_baseline.py, which
never see the day they predict.

Usage:
    streamlit run app/dashboard.py

Requires (run once, in this order):
    python src/run_pipeline.py --start 2024-01-01 --end 2026-12-01
    python src/train_baseline.py --target all --test-days 365 --refit-every 30 --tag year

The second command is optional: without it only the last 28 days are shown.
"""

from datetime import date, timedelta
from pathlib import Path

import charts
import pandas as pd
import streamlit as st

GOLD_DIR = Path("data/gold")  # <target>_predictions[_year].parquet, from train_baseline.py
SILVER_DIR = Path("data/silver")
TARGETS = {"demand": "Demand", "solar": "Solar", "wind": "Wind"}
PERIODS = {"Full year": "_year", "Last 28 days": ""}  # label -> file suffix
HOURLY_FROM_DAYS = 14  # longer ranges are averaged to hours to stay readable and fast

st.set_page_config(page_title="GridForecast", page_icon="⚡", layout="wide")


# --- Data ---------------------------------------------------------------------------
# File modification times are part of the cache key, so a retrain shows up on reload.

@st.cache_data
def read_table(path: str, modified: float, columns: list[str] | None = None) -> pd.DataFrame:
    """Read a Parquet table with naive local (Europe/Madrid) timestamps, which charts need."""
    df = pd.read_parquet(path, columns=columns)
    df.index = df.index.tz_localize(None)
    # The repeated hour of the October clock change would draw a line going back in time.
    return df[~df.index.duplicated()].sort_index()


def predictions_path(target: str, suffix: str) -> Path:
    return GOLD_DIR / f"{target}_predictions{suffix}.parquet"


def load_predictions(target: str, suffix: str) -> pd.DataFrame:
    path = predictions_path(target, suffix)
    return read_table(str(path), path.stat().st_mtime)


@st.cache_data
def load_mix(path: str, modified: float) -> pd.DataFrame:
    return charts.fold_mix(read_table(path, modified))


@st.cache_data
def summary(target: str, suffix: str, modified: float) -> dict[str, float]:
    """Headline numbers of one target over a whole test period."""
    df = load_predictions(target, suffix)
    return {**charts.improvement(df), "coverage": charts.inside_interval(df)["90"].mean() * 100}


def summaries(suffix: str) -> dict[str, dict[str, float]]:
    return {
        t: summary(t, suffix, predictions_path(t, suffix).stat().st_mtime)
        for t in TARGETS if predictions_path(t, suffix).exists()
    }


# --- Small UI helpers -----------------------------------------------------------------

def pick_target(key: str) -> str:
    return st.segmented_control(
        "What to forecast", ready, default=ready[0], format_func=TARGETS.get, key=key,
        required=True,
    )


def pick_days(first: date, last: date, key: str) -> tuple[date, date]:
    """Date range, one week by default. While only one end is picked, show that single day."""
    chosen = st.date_input(
        "Days shown", value=(max(first, last - timedelta(days=6)), last),
        min_value=first, max_value=last, key=key,
    )
    return (chosen[0], chosen[-1]) if chosen else (first, last)


def select_days(df: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    return df.loc[str(start):str(end)]


def show_data(table: pd.DataFrame, decimals: int = 0) -> None:
    with st.expander("Show data"):
        st.dataframe(table.round(decimals), width="stretch")


def named(df: pd.DataFrame) -> pd.DataFrame:
    """Display names instead of column codes, for the tables."""
    names = {k: v[0] for k, v in charts.SERIES.items()}
    for level in charts.LEVELS:
        names[f"gbm_lo{level}"] = f"{level}% interval, low"
        names[f"gbm_hi{level}"] = f"{level}% interval, high"
    return df.rename(columns=names)


# Less empty space above and below the page than Streamlit's default.
st.html("<style>[data-testid=stMainBlockContainer] {padding: 2.5rem 5rem 2rem}</style>")

# --- Header ---------------------------------------------------------------------------
st.title("GridForecast")
st.markdown(
    "Spain's electricity demand, solar and wind, forecast **one day ahead** and compared "
    "with the official forecast published by ENTSO-E, the European network of grid operators."
)

periods = [p for p, s in PERIODS.items() if any(predictions_path(t, s).exists() for t in TARGETS)]
if not periods:
    st.warning(
        "No predictions found yet. Run the pipeline first:\n\n"
        "```\npython src/run_pipeline.py --start 2024-01-01 --end 2026-12-01\n```"
    )
    st.stop()

period = st.segmented_control(
    "Test period", periods, default=periods[0], key="period", required=True,
    help="Full year: model refitted every 30 days. Last 28 days: refitted every day.",
)
suffix = PERIODS[period]
ready = [t for t in TARGETS if predictions_path(t, suffix).exists()]

overview, forecast, errors, uncertainty, generation = st.tabs(
    ["Overview", "Forecast", "Errors", "Uncertainty", "Generation mix"]
)

# --- Overview -------------------------------------------------------------------------
with overview:
    stats = summaries(suffix)
    index = load_predictions(ready[0], suffix).index
    st.caption(
        f"Test period: {index.min():%d %b %Y} to {index.max():%d %b %Y}. The error is the mean "
        "absolute error (MAE): how many megawatts the forecast misses by, on average. Days without "
        "an ENTSO-E solar or wind forecast are skipped, so those two start a few days earlier."
    )
    for target, s in stats.items():
        st.subheader(TARGETS[target])
        tiles = st.columns(4)
        tiles[0].metric("Our error", f"{s['ours']:,.0f} MW", border=True)
        tiles[1].metric("ENTSO-E error", f"{s['entsoe']:,.0f} MW", border=True)
        tiles[2].metric(
            "Lower error than ENTSO-E", f"{s['gain']:.1f}%", border=True,
            help=f"95% interval: {s['lo']:.1f}% to {s['hi']:.1f}% (bootstrap over weeks)",
        )
        tiles[3].metric(
            "Coverage of the 90% interval", f"{s['coverage']:.1f}%", border=True,
            help="Share of actual values inside our 90% interval. The ideal is 90%.",
        )

    recent = summaries("")
    ties = ", ".join(
        f"{TARGETS[t].lower()} {s['gain']:.1f}% ({s['lo']:.1f} to {s['hi']:.1f})"
        for t, s in recent.items()
    )
    st.container(border=True).markdown(
        ":material/info: **Read this before quoting the numbers.** The full-year test overlaps the period used "
        "to tune the model. The last 28 days were not used for tuning, and there our edge over "
        f"ENTSO-E is a statistical tie: {ties or 'not computed yet'}."
    )
    st.subheader("How much lower is our error than ENTSO-E's?")
    st.caption("The black line is the 95% interval. If it crosses zero, the result is a tie.")
    gains = pd.DataFrame(
        [{"target": TARGETS[t], **{k: s[k] for k in ("gain", "lo", "hi")}}
         for t, s in stats.items()]
    )
    st.altair_chart(charts.improvement_chart(gains), width="stretch")

    show_data(
        pd.DataFrame(stats).T.rename(index=TARGETS, columns={
            "ours": "Our MAE (MW)", "entsoe": "ENTSO-E MAE (MW)", "gain": "Lower error (%)",
            "lo": "95% interval, from (%)", "hi": "95% interval, to (%)",
            "coverage": "Coverage of the 90% interval (%)",
        }), decimals=1,
    )

# --- Forecast -------------------------------------------------------------------------
with forecast:
    left, right = st.columns([2, 1])
    with left:
        target = pick_target("forecast_target")
    preds = load_predictions(target, suffix)
    with right:
        start, end = pick_days(
            preds.index.min().date(), preds.index.max().date(), f"days_{target}{suffix}"
        )
    hourly = (end - start).days + 1 > HOURLY_FROM_DAYS
    window = charts.regular(select_days(preds, start, end), "1h" if hourly else "15min")
    st.subheader(f"{TARGETS[target]}: forecast against reality")
    st.caption(
        "Blue bands are our prediction intervals: the darker one should contain the actual value "
        "80% of the time, the full band 90%. Move the pointer over the chart to read every value."
        + (" Hourly averages." if hourly else "")
    )
    if window["actual"].notna().any():
        st.altair_chart(charts.forecast_chart(window, hourly), width="stretch")
        if window["gbm"].isna().any():
            st.caption("Gaps: ENTSO-E published no forecast or no actual value for those hours.")
        show_data(named(window.drop(columns=["naive_24h", "naive_168h"])))
    else:
        st.info("No forecast for these days: ENTSO-E did not publish its own. Pick other days.")

# --- Errors ---------------------------------------------------------------------------
with errors:
    left, right = st.columns([2, 1], vertical_alignment="bottom")
    with left:
        target = pick_target("errors_target")
    with right:
        naive = st.toggle(
            "Add the naive rules", key="naive",
            help="Repeat yesterday, or repeat last week. Any useful model must beat them.",
        )
    preds = load_predictions(target, suffix)
    models = ["gbm", "entsoe"] + (["naive_168h", "naive_24h"] if naive else [])
    err = charts.abs_errors(preds, models)

    st.subheader(f"{TARGETS[target]}: error by hour of the day")
    st.caption("Mean absolute error over the whole test period. Lower is better.")
    by_hour = err.groupby(err.index.hour).mean().rename_axis("Hour")
    st.altair_chart(charts.error_by_hour_chart(by_hour), width="stretch")
    show_data(named(by_hour))

    monthly = (err.index.max() - err.index.min()).days > 62
    st.subheader(f"{TARGETS[target]}: error by {'month' if monthly else 'day'}")
    st.caption("Every forecast is scored on the same quarter-hours.")
    over_time = charts.regular(err, "MS" if monthly else "1D")
    st.altair_chart(charts.error_over_time_chart(over_time, monthly), width="stretch")
    show_data(named(over_time))

# --- Uncertainty ----------------------------------------------------------------------
with uncertainty:
    target = pick_target("uncertainty_target")
    preds = load_predictions(target, suffix)
    inside = charts.inside_interval(preds)
    coverage_names = {k: f"{v[0]} (%)" for k, v in charts.LEVELS.items()}

    st.subheader(f"{TARGETS[target]}: do the intervals keep their promise, hour by hour?")
    st.caption(
        "A 90% interval is honest if about 90% of the actual values fall inside it. Below the "
        "dashed line the interval is too narrow; above it, wider than needed."
    )
    by_hour = inside.groupby(inside.index.hour).mean().rename_axis("Hour") * 100
    st.altair_chart(charts.coverage_chart(by_hour, by_hour=True), width="stretch")
    show_data(by_hour.rename(columns=coverage_names), decimals=1)

    st.subheader(f"{TARGETS[target]}: coverage over the last 7 days")
    st.caption("Each point covers the 7 days up to it. Dips are weeks the model was overconfident.")
    rolling = charts.rolling_coverage(preds)
    st.altair_chart(charts.coverage_chart(rolling, by_hour=False), width="stretch")
    show_data(rolling.rename(columns=coverage_names), decimals=1)

# --- Generation mix -------------------------------------------------------------------
with generation:
    files = sorted(SILVER_DIR.glob("*.parquet"), key=lambda f: f.stat().st_mtime)
    if not files:
        st.info("No silver table found. Run `python src/build_silver.py` first.")
    else:
        mix = load_mix(str(files[-1]), files[-1].stat().st_mtime)
        with st.columns([1, 2])[0]:
            start, end = pick_days(mix.index.min().date(), mix.index.max().date(), "mix_days")
        n_days = (end - start).days + 1
        freq = "15min" if n_days <= HOURLY_FROM_DAYS else "1h" if n_days <= 60 else "1D"
        shown = charts.regular(select_days(mix, start, end), freq).fillna(0)
        st.subheader("Where Spain's electricity came from")
        st.caption(
            "Average generation by technology. “Other” groups coal, oil, biomass, waste and "
            "other small sources."
            + {"15min": "", "1h": " Hourly averages.", "1D": " Daily averages."}[freq]
        )
        st.altair_chart(charts.mix_chart(shown), width="stretch")
        show_data(shown)

# --- Footer ---------------------------------------------------------------------------
st.divider()
st.caption(
    "Electricity data: [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/). "
    "Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0). "
    "Times are Europe/Madrid."
)
