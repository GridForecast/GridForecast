"""
Chart and scoring helpers for the GridForecast dashboard.

No Streamlit here: every function takes a DataFrame and returns a DataFrame or
an Altair chart, so they can be tested without running the app.

Color rule: a color belongs to a series, never to its position or rank, so a
forecast looks the same in every chart. The order of the four forecasts and the
order of the generation stack were checked for color-blind safety between
neighbors; the two naive rules are also dashed when drawn as lines.
"""

import altair as alt
import numpy as np
import pandas as pd

INK = "#191919"        # actual values and main text
MUTED = "#666666"      # axis text and reference lines
GRID = "#ececec"
OURS = "#257de0"

# Column in the predictions table -> display name, color.
SERIES = {
    "actual": ("Actual", INK),
    "gbm": ("GridForecast", OURS),
    "entsoe": ("ENTSO-E", "#f47230"),
    "naive_168h": ("Same time last week", "#00b894"),
    "naive_24h": ("Same time yesterday", "#f2a600"),
}
# Two shades of our own blue: both levels describe the GridForecast interval.
LEVELS = {"80": ("80% interval", "#519ced"), "90": ("90% interval", "#0f4a96")}

# Generation mix, bottom to top of the stack: display name -> (silver columns, color).
MIX = {
    "Nuclear": (["gen_nuclear"], "#6a4ce2"),
    "Hydro": (["gen_hydro_pumped_storage", "gen_hydro_run_of_river_and_pondage",
               "gen_hydro_water_reservoir"], "#00b894"),
    "Gas": (["gen_fossil_gas"], "#ec4647"),
    "Solar": (["gen_solar"], "#f2a600"),
    "Wind": (["gen_wind_onshore"], "#008a17"),
}
OTHER_COLOR = "#b3b3b3"


# --- Numbers ----------------------------------------------------------------------

def scored(df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Rows where the actual value and every listed model exist (same points for all)."""
    return df.dropna(subset=["actual", *models])


def abs_errors(df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Absolute error of each model, on the rows where all of them have a value."""
    common = scored(df, models)
    return common[models].sub(common["actual"], axis=0).abs()


def improvement(df: pd.DataFrame, n_boot: int = 2000) -> dict[str, float]:
    """MAE of both forecasts and our % gain over ENTSO-E, with a 95% interval.

    The interval is a bootstrap over blocks of 7 days: errors of neighboring hours
    and days are alike, so resampling single points would look falsely certain.
    """
    err = abs_errors(df, ["gbm", "entsoe"])
    daily = err.groupby(err.index.date).mean()
    blocks = daily.groupby(np.arange(len(daily)) // 7).sum().to_numpy()
    rng = np.random.default_rng(0)
    picks = rng.integers(0, len(blocks), size=(n_boot, len(blocks)))
    totals = blocks[picks].sum(axis=1)
    lo, hi = np.percentile((1 - totals[:, 0] / totals[:, 1]) * 100, [2.5, 97.5])
    ours, entsoe = err["gbm"].mean(), err["entsoe"].mean()
    return {"ours": ours, "entsoe": entsoe, "gain": (1 - ours / entsoe) * 100, "lo": lo, "hi": hi}


def inside_interval(df: pd.DataFrame) -> pd.DataFrame:
    """1 where the actual value falls inside the interval, else 0; one column per level."""
    valid = df.dropna(subset=["actual", "gbm_lo90", "gbm_hi90"])
    return pd.DataFrame({
        level: valid["actual"].between(valid[f"gbm_lo{level}"], valid[f"gbm_hi{level}"])
        for level in LEVELS
    }).astype(float)


def rolling_coverage(df: pd.DataFrame, days: int = 7) -> pd.DataFrame:
    """Coverage (%) over the previous `days` days; blank until the window is full."""
    daily = inside_interval(df).resample("1D").mean()
    return daily.rolling(days, min_periods=days).mean() * 100


def fold_mix(silver: pd.DataFrame) -> pd.DataFrame:
    """Group generation columns into the technologies of MIX plus "Other" (MW).

    Consumption columns (pumping, battery charging) are not generation and are left out.
    """
    gen = silver.filter(like="gen_").fillna(0)
    gen = gen[[c for c in gen.columns if not c.endswith("consumption")]]
    out, used = {}, []
    for name, (columns, _) in MIX.items():
        present = [c for c in columns if c in gen]
        out[name] = gen[present].sum(axis=1)
        used += present
    out["Other"] = gen.drop(columns=used).sum(axis=1)
    return pd.DataFrame(out)


def regular(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Average to a regular time grid; missing periods become NaN, so lines show a gap."""
    out = df.resample(freq).mean()
    out.index.name = "time"
    return out


# --- Charts -----------------------------------------------------------------------

def _style(chart: alt.Chart, height: int) -> alt.Chart:
    return (
        chart.properties(height=height)
        .configure_view(stroke=None)
        .configure_axis(
            gridColor=GRID, domainColor="#cccccc", tickColor="#cccccc",
            labelColor=MUTED, titleColor=MUTED, labelFontSize=12, titleFontSize=12,
            titleFontWeight="normal", labelPadding=6,
        )
        .configure_axisX(grid=False)
        .configure_legend(
            orient="top", direction="horizontal", title=None, labelColor=INK,
            labelFontSize=13, symbolSize=160, symbolStrokeWidth=3, columnPadding=20, offset=12,
        )
    )


def _color(names: list[str], colors: list[str], symbol: str = "square") -> alt.Color:
    return alt.Color("series:N", sort=names, legend=alt.Legend(title=None, symbolType=symbol),
                     scale=alt.Scale(domain=names, range=colors))


def _long(df: pd.DataFrame, x: str) -> pd.DataFrame:
    """Wide table (known columns) -> long table with display names, for colored marks."""
    names = df.rename(columns={k: v[0] for k, v in SERIES.items()})
    return names.rename_axis(x).reset_index().melt(x, var_name="series", value_name="value")


def _crosshair(wide: pd.DataFrame, x: alt.X, tooltip: list[alt.Tooltip]) -> alt.Chart:
    """Vertical rule that snaps to the nearest x and lists every value there."""
    hover = alt.selection_point(
        nearest=True, on="pointerover", encodings=["x"], empty=False, clear="pointerout"
    )
    return (
        alt.Chart(wide).mark_rule(color=MUTED, strokeWidth=1)
        .encode(x=x, opacity=alt.condition(hover, alt.value(0.7), alt.value(0)), tooltip=tooltip)
        .add_params(hover)
    )


def improvement_chart(rows: pd.DataFrame) -> alt.Chart:
    """Horizontal bars: % lower error than ENTSO-E per target, with the 95% interval."""
    base = alt.Chart(rows).encode(
        y=alt.Y("target:N", title=None, sort=None, axis=alt.Axis(
            labelColor=INK, labelFontSize=14, ticks=False, domain=False)),
        tooltip=[
            alt.Tooltip("target:N", title="Target"),
            alt.Tooltip("gain:Q", title="Lower error (%)", format=".1f"),
            alt.Tooltip("lo:Q", title="95% interval, from", format=".1f"),
            alt.Tooltip("hi:Q", title="95% interval, to", format=".1f"),
        ],
    )
    x_title = "Lower mean error than ENTSO-E (%)"
    bars = base.mark_bar(size=20, color=OURS, cornerRadiusEnd=4).encode(
        x=alt.X("gain:Q", title=x_title, axis=alt.Axis(tickCount=6))
    )
    whisker = base.mark_rule(color=INK, strokeWidth=1.5).encode(
        x=alt.X("lo:Q", title=x_title), x2="hi:Q"
    )
    label = base.mark_text(align="left", dx=8, color=INK, fontSize=14, fontWeight=600).encode(
        x="label_x:Q", text=alt.Text("label:N")
    )
    rows["label_x"] = rows[["gain", "hi"]].max(axis=1)
    rows["label"] = rows["gain"].map("{:.1f}%".format)
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#cccccc").encode(x="x:Q")
    return _style(zero + bars + whisker + label, 170)


def forecast_chart(wide: pd.DataFrame, hourly: bool) -> alt.Chart:
    """Actual, our forecast with its 80% and 90% bands, and ENTSO-E, with a crosshair."""
    data = wide.rename_axis("time").reset_index()
    x = alt.X("time:T", title=None, axis=alt.Axis(
        format="%d %b", labelOverlap=True, tickCount=min(12, max(2, len(set(wide.index.date))))))
    y = alt.Scale(zero=False, nice=True)
    bands = [
        alt.Chart(data).mark_area(color=OURS, opacity=0.18).encode(
            x=x, y=alt.Y(f"gbm_lo{lv}:Q", scale=y, title="MW"), y2=f"gbm_hi{lv}:Q")
        for lv in ("90", "80")
    ]
    order = ["entsoe", "gbm", "actual"]  # drawn last = on top
    names = [SERIES[k][0] for k in ("actual", "gbm", "entsoe")]
    colors = [SERIES[k][1] for k in ("actual", "gbm", "entsoe")]
    lines = [
        alt.Chart(_long(wide[[k]], "time")).mark_line(strokeWidth=2).encode(
            x=x, y=alt.Y("value:Q", scale=y, title="MW"),
            color=_color(names, colors, "stroke"))
        for k in order
    ]
    number = {"type": "quantitative", "format": ",.0f"}
    tooltip = [
        alt.Tooltip("time:T", title="Hour" if hourly else "Time", format="%a %d %b %Y, %H:%M"),
        alt.Tooltip("actual", title="Actual (MW)", **number),
        alt.Tooltip("gbm", title="GridForecast (MW)", **number),
        alt.Tooltip("entsoe", title="ENTSO-E (MW)", **number),
        *(alt.Tooltip(f"gbm_{side}{lv}", title=f"{lv}% interval, {word} (MW)", **number)
          for lv in ("80", "90") for side, word in (("lo", "low"), ("hi", "high"))),
    ]
    return _style(alt.layer(*bands, *lines, _crosshair(data, x, tooltip)), 440)


def error_by_hour_chart(by_hour: pd.DataFrame) -> alt.Chart:
    """Grouped bars: MAE per hour of the day, one bar per forecast."""
    keys = list(by_hour.columns)
    names = [SERIES[k][0] for k in keys]
    data = _long(by_hour, "hour")
    chart = alt.Chart(data).mark_bar(
        cornerRadiusTopLeft=3, cornerRadiusTopRight=3
    ).encode(
        x=alt.X("hour:O", title="Hour of the day",
                axis=alt.Axis(labelAngle=0), scale=alt.Scale(paddingInner=0.3)),
        xOffset=alt.XOffset("series:N", sort=names,
                            scale=alt.Scale(domain=names, paddingInner=0.12)),
        y=alt.Y("value:Q", title="Mean absolute error (MW)"),
        color=_color(names, [SERIES[k][1] for k in keys]),
        tooltip=[
            alt.Tooltip("hour:O", title="Hour"),
            alt.Tooltip("series:N", title="Forecast"),
            alt.Tooltip("value:Q", title="MAE (MW)", format=",.0f"),
        ],
    )
    return _style(chart, 320)


def error_over_time_chart(errors: pd.DataFrame, monthly: bool) -> alt.Chart:
    """Lines: MAE per month (or per day on short periods), one line per forecast."""
    keys = list(errors.columns)
    names = [SERIES[k][0] for k in keys]
    label = "%b %Y" if monthly else "%d %b"
    x = alt.X("time:T", title=None, axis=alt.Axis(
        format=label, labelOverlap=True, tickCount="month" if monthly else 10))
    lines = alt.Chart(_long(errors, "time")).mark_line(
        strokeWidth=2, point=alt.OverlayMarkDef(size=60, filled=True) if monthly else False
    ).encode(
        x=x, y=alt.Y("value:Q", title="Mean absolute error (MW)"),
        color=_color(names, [SERIES[k][1] for k in keys], "stroke"),
        strokeDash=alt.StrokeDash("series:N", title=None, sort=names, scale=alt.Scale(
            domain=names, range=[[6, 3] if k.startswith("naive") else [1, 0] for k in keys])),
    )
    tooltip = [alt.Tooltip("time:T", title="Month" if monthly else "Day", format=label)] + [
        alt.Tooltip(k, type="quantitative", title=f"{SERIES[k][0]} (MW)", format=",.0f")
        for k in keys
    ]
    wide = errors.rename_axis("time").reset_index()
    return _style(alt.layer(lines, _crosshair(wide, x, tooltip)), 320)


def coverage_chart(coverage: pd.DataFrame, by_hour: bool) -> alt.Chart:
    """Achieved coverage of the 80% and 90% intervals, with their targets as dashed lines."""
    key = "hour" if by_hour else "time"
    names = [v[0] for v in LEVELS.values()]
    wide = coverage.rename_axis(key).reset_index()
    data = (
        coverage.rename(columns={k: v[0] for k, v in LEVELS.items()})
        .rename_axis(key).reset_index().melt(key, var_name="series", value_name="value")
    )
    if by_hour:
        x = alt.X("hour:Q", title="Hour of the day",
                  scale=alt.Scale(domain=[0, 23], nice=False),
                  axis=alt.Axis(values=list(range(24)), format="d"))
        first = alt.Tooltip("hour:Q", title="Hour", format="d")
    else:
        x = alt.X("time:T", title=None,
                  axis=alt.Axis(format="%b %Y" if len(coverage) > 62 else "%d %b",
                                labelOverlap=True, tickCount=8))
        first = alt.Tooltip("time:T", title="7 days ending", format="%d %b %Y")
    low = float(np.nanmin(coverage.to_numpy()))
    y = alt.Scale(domain=[max(0, min(60, np.floor(low / 10) * 10)), 100], nice=False)
    lines = alt.Chart(data).mark_line(strokeWidth=2).encode(
        x=x, y=alt.Y("value:Q", scale=y, title="Actual values inside the interval (%)"),
        color=_color(names, [v[1] for v in LEVELS.values()], "stroke"),
    )
    targets = pd.DataFrame({"y": [80, 90], "label": ["Target 80%", "Target 90%"]})
    rules = alt.Chart(targets).mark_rule(
        color=MUTED, strokeWidth=1.5, strokeDash=[6, 4]
    ).encode(y=alt.Y("y:Q", scale=y))
    labels = alt.Chart(targets).mark_text(
        align="left", dx=6, color=MUTED, fontSize=12
    ).encode(x=alt.value("width"), y=alt.Y("y:Q", scale=y), text="label:N")
    tooltip = [first] + [
        alt.Tooltip(k, type="quantitative", title=f"{v[0]} (%)", format=".1f")
        for k, v in LEVELS.items()
    ]
    chart = alt.layer(rules, lines, labels, _crosshair(wide, x, tooltip))
    return _style(chart, 300)


def mix_chart(mix: pd.DataFrame) -> alt.Chart:
    """Stacked area of generation by technology."""
    names = list(mix.columns)
    colors = [MIX[n][1] if n in MIX else OTHER_COLOR for n in names]
    data = mix.rename_axis("time").reset_index()
    data["Total"] = mix.sum(axis=1).to_numpy()
    long = mix.rename_axis("time").reset_index().melt("time", var_name="series")
    long["order"] = long["series"].map({n: i for i, n in enumerate(names)})
    x = alt.X("time:T", title=None, axis=alt.Axis(
        format="%d %b", labelOverlap=True, tickCount=min(12, max(2, len(set(mix.index.date))))))
    area = alt.Chart(long).mark_area(
        stroke="#ffffff", strokeWidth=1.5
    ).encode(
        x=x, y=alt.Y("value:Q", stack="zero", title="MW"),
        color=_color(names, colors), order=alt.Order("order:Q"),
    )
    tooltip = [alt.Tooltip("time:T", title="Time", format="%a %d %b %Y, %H:%M")] + [
        alt.Tooltip(n, type="quantitative", title=f"{n} (MW)", format=",.0f")
        for n in [*reversed(names), "Total"]
    ]
    return _style(alt.layer(area, _crosshair(data, x, tooltip)), 440)
