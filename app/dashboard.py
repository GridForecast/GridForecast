"""
GridForecast dashboard (prototype).

Shows, for Spain, how our day-ahead forecasts (demand, solar, wind) compare with what
actually happened and with ENTSO-E's official forecast, over the walk-forward
test period produced by src/train_baseline.py. Every number on screen is
computed from out-of-sample predictions only.

Usage:
    streamlit run app/dashboard.py

Requires (run once, in this order):
    python src/ingest.py --start 2024-01-01 --end 2026-12-01
    python src/build_silver.py
    python src/train_baseline.py
"""

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

GOLD_DIR = Path("data/gold")  # <target>_predictions.parquet, written by train_baseline.py
TARGET_LABELS = {"demand": "Demand", "solar": "Solar generation", "wind": "Wind generation"}
SILVER_DIR = Path("data/silver")

# Display names for the model columns written by train_baseline.py.
MODEL_LABELS = {
    "gbm": "GridForecast (gradient boosting)",
    "entsoe": "ENTSO-E official forecast",
    "naive_168h": "Same time last week",
    "naive_24h": "Same time yesterday",
}

st.set_page_config(page_title="GridForecast", layout="wide")


@st.cache_data
def load_predictions(target: str) -> pd.DataFrame | None:
    path = GOLD_DIR / f"{target}_predictions.parquet"
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    # Streamlit charts handle naive local timestamps best; data is Europe/Madrid.
    df.index = df.index.tz_localize(None)
    return df


@st.cache_data
def load_generation_mix() -> pd.DataFrame | None:
    files = sorted(SILVER_DIR.glob("*.parquet"), key=lambda f: f.stat().st_mtime)
    if not files:
        return None
    silver = pd.read_parquet(files[-1])
    gen = silver.filter(like="gen_").drop(columns=silver.filter(like="consumption").columns)
    gen.columns = [c.removeprefix("gen_").replace("_", " ") for c in gen.columns]
    gen.index = gen.index.tz_localize(None)
    return gen


def mae_table(df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """MAE and nMAE per model on the rows where every selected model has a value."""
    common = df.dropna(subset=["actual", *models])
    rows = []
    for m in models:
        err = (common[m] - common["actual"]).abs()
        rows.append({
            "model": m,
            "MAE (MW)": err.mean(),
            "nMAE (%)": err.mean() / common["actual"].mean() * 100,
        })
    return pd.DataFrame(rows).set_index("model").sort_values("MAE (MW)")


# --- Header -----------------------------------------------------------------
st.title("GridForecast — Spain's electricity, one day ahead")
st.caption(
    "How well can we predict tomorrow's electricity demand and renewable output, and "
    "do we beat the grid operators' own forecast? All predictions below are "
    "out-of-sample (walk-forward: the model never sees the day it predicts)."
)

ready = [t for t in TARGET_LABELS if (GOLD_DIR / f"{t}_predictions.parquet").exists()]
if not ready:
    st.warning(
        "No predictions found yet. Run the pipeline first:\n\n"
        "```\npython src/ingest.py --start 2024-01-01 --end 2026-12-01\n"
        "python src/build_silver.py\npython src/train_baseline.py --target all\n```"
    )
    st.stop()

target = st.sidebar.radio("What to forecast", ready, format_func=TARGET_LABELS.get)
preds = load_predictions(target)
what = TARGET_LABELS[target].lower()

available = [m for m in MODEL_LABELS if m in preds and preds[m].notna().any()]

# --- Sidebar controls ---------------------------------------------------------
st.sidebar.header("Controls")
days = sorted(set(preds.index.date))
start_day, end_day = st.sidebar.select_slider(
    "Days shown", options=days, value=(days[max(0, len(days) - 7)], days[-1])
)
default_models = [m for m in ("gbm", "entsoe") if m in available] or available[:1]
chosen = st.sidebar.multiselect(
    "Forecasts to compare",
    options=available,
    default=default_models,
    format_func=MODEL_LABELS.get,
)
if not chosen:
    st.info("Pick at least one forecast in the sidebar.")
    st.stop()

window = preds[(preds.index.date >= start_day) & (preds.index.date <= end_day)]

# --- KPI row ---------------------------------------------------------------------
scores = mae_table(window, chosen)
cols = st.columns(len(scores))
best = scores["MAE (MW)"].min()
for col, (model, row) in zip(cols, scores.iterrows(), strict=True):
    delta = None if row["MAE (MW)"] == best else f"+{row['MAE (MW)'] - best:,.0f} MW vs best"
    col.metric(
        MODEL_LABELS[model],
        f"{row['MAE (MW)']:,.0f} MW",
        delta=delta,
        delta_color="inverse",
        help=f"Mean absolute error; nMAE {row['nMAE (%)']:.2f}% of the mean actual value",
    )
st.caption(
    f"Scored on {len(window.dropna(subset=['actual', *chosen])):,} quarter-hours, "
    "the same ones for every forecast. Lower is better."
)

# --- Actual vs forecasts -----------------------------------------------------------
st.subheader(f"Actual {what} vs forecasts")
chart = window[["actual", *chosen]].rename(columns={"actual": "Actual", **MODEL_LABELS})
st.line_chart(chart, y_label="MW")

# --- Uncertainty: conformal prediction intervals ----------------------------------------
if {"gbm_lo90", "gbm_hi90"} <= set(window.columns):
    st.subheader("Our forecast with its uncertainty")
    st.caption(
        "The shaded band is a 90% prediction interval (split conformal, calibrated on the "
        "model's own out-of-sample errors from the previous weeks). If it is honest, the "
        f"actual {what} should fall inside it about 90% of the time. The band is "
        "calibrated separately for each hour of the day."
    )
    level = st.radio("Interval", ["90%", "80%"], horizontal=True)
    tag = level.rstrip("%")
    band = window[["actual", "gbm", f"gbm_lo{tag}", f"gbm_hi{tag}"]].dropna()
    band = band.rename(columns={f"gbm_lo{tag}": "lo", f"gbm_hi{tag}": "hi"})
    band.index.name = "time"
    band = band.reset_index()

    inside = ((band["actual"] >= band["lo"]) & (band["actual"] <= band["hi"])).mean() * 100
    c1, c2 = st.columns(2)
    c1.metric(f"Coverage of the {level} interval", f"{inside:.1f}%",
              delta=f"{inside - float(tag):+.1f} pts vs target", delta_color="off")
    c2.metric("Mean interval width", f"{(band['hi'] - band['lo']).mean():,.0f} MW")

    base = alt.Chart(band).encode(x=alt.X("time:T", title=None))
    area = base.mark_area(opacity=0.25).encode(
        y=alt.Y("lo:Q", title="MW", scale=alt.Scale(zero=False)), y2="hi:Q"
    )
    lines = base.transform_fold(["actual", "gbm"], as_=["series", "MW"]).mark_line().encode(
        y="MW:Q",
        color=alt.Color(
            "series:N",
            scale=alt.Scale(domain=["actual", "gbm"]),
            legend=alt.Legend(title=None, labelExpr="datum.label == 'gbm' ? "
                              "'GridForecast' : 'Actual'"),
        ),
    )
    st.altair_chart(area + lines, width="stretch")

# --- Where does each forecast miss? ---------------------------------------------------
left, right = st.columns(2)
with left:
    st.subheader("Error by hour of day")
    err = window[chosen].sub(window["actual"], axis=0).abs()
    by_hour = err.groupby(window.index.hour).mean().rename(columns=MODEL_LABELS)
    by_hour.index.name = "hour"
    st.bar_chart(by_hour, y_label="MAE (MW)", stack=False)
with right:
    st.subheader("Daily error")
    by_day = err.groupby(window.index.date).mean().rename(columns=MODEL_LABELS)
    st.bar_chart(by_day, y_label="MAE (MW)", stack=False)

# --- Context: what was generating the power --------------------------------------------
mix = load_generation_mix()
if mix is not None:
    st.subheader("Generation mix over the same days")
    mix_window = mix[(mix.index.date >= start_day) & (mix.index.date <= end_day)]
    st.area_chart(mix_window, y_label="MW")

st.divider()
st.caption(
    "Data: ENTSO-E Transparency Platform (Spain, 15-minute resolution). "
    "Prototype dashboard."
)
