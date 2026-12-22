"""
Build the silver layer for GridForecast.

Reads the raw (bronze) layer produced by src/ingest.py, cleans and combines
the data families (demand, generation, wind/solar forecast and, when present,
ENTSO-E's day-ahead load forecast and the day-ahead temperature forecast from
src/ingest_weather.py) into a single model-ready table, and saves it to
data/silver/ as Parquet.

All values are in MW. Cleaning steps:
  - Drop generation columns that are all zero for the country/window.
  - Give every column a tidy snake_case name, prefixed by source
    (demand, gen_*, fcst_*).
  - Combine every raw file of a feed (e.g. a historical backfill plus later
    weekly pulls) into one series; where windows overlap, the newest pull wins.
  - Align the sources on a shared 15-min timestamp index. Actuals (demand and
    generation) are inner-joined; forecasts are left-joined, so a day on which
    ENTSO-E did not publish one forecast (e.g. wind/solar on 2026-11-06..12)
    keeps its actual values, with NaN in the missing forecast columns.

Usage:
    python src/build_silver.py

Requires the raw layer to exist (run src/ingest.py first).
"""

import re
from pathlib import Path

import pandas as pd

COUNTRY_CODE = "ES"
RAW_DIR = Path("data/raw") / COUNTRY_CODE.lower()
SILVER_DIR = Path("data/silver")


def _slug(text: str) -> str:
    """Lowercase snake_case slug (letters, digits and underscores only)."""
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def read_feed(subdir: str, required: bool = True) -> pd.DataFrame | None:
    """Read and combine every Parquet file of one raw feed.

    Files are concatenated oldest-modified first, so for timestamps that appear
    in more than one pull the most recently downloaded value is kept.
    Returns None for an optional feed that has not been downloaded yet.
    """
    files = sorted((RAW_DIR / subdir).glob("*.parquet"), key=lambda f: f.stat().st_mtime)
    if not files:
        if not required:
            return None
        raise SystemExit(
            f"No parquet in {RAW_DIR / subdir}. Run `python src/ingest.py` first."
        )
    df = pd.concat(pd.read_parquet(f) for f in files)
    df = df[~df.index.duplicated(keep="last")]
    return df.sort_index()


def clean_load(df: pd.DataFrame) -> pd.DataFrame:
    """Demand: keep the actual load column, renamed to `demand`."""
    return df.rename(columns={"Actual Load": "demand"})[["demand"]]


def clean_generation(df: pd.DataFrame) -> pd.DataFrame:
    """Generation: drop all-zero technologies and tidy the column names."""
    df = df.loc[:, (df != 0).any()]

    def rename(col: str) -> str:
        col = col.replace(" - Actual Aggregated", "")
        col = col.replace(" - Actual Consumption", " consumption")
        return "gen_" + _slug(col)

    return df.rename(columns=rename)


def clean_forecast(df: pd.DataFrame) -> pd.DataFrame:
    """Wind/solar forecast: prefix columns with `fcst_`."""
    return df.rename(columns=lambda c: "fcst_" + _slug(c))


def clean_load_forecast(df: pd.DataFrame) -> pd.DataFrame:
    """ENTSO-E day-ahead load forecast, renamed to `fcst_load`."""
    return df.rename(columns={"Forecasted Load": "fcst_load"})[["fcst_load"]]


def main() -> None:
    silver = (
        clean_load(read_feed("load"))
        .join(clean_generation(read_feed("generation")), how="inner")
        .join(clean_forecast(read_feed("wind_solar_forecast")), how="left")
    )
    load_fcst = read_feed("load_forecast", required=False)
    if load_fcst is not None:
        silver = silver.join(clean_load_forecast(load_fcst), how="left")
    else:
        print("Note: no load_forecast feed yet; re-run src/ingest.py to add fcst_load.")

    # Optional: day-ahead temperature forecast (hourly) from src/ingest_weather.py.
    # Each quarter-hour takes the value of its hour; a left join keeps rows even
    # where weather is missing (the model handles NaN).
    weather = read_feed("weather", required=False)
    if weather is not None:
        temp = weather["temp_fcst"].reindex(
            silver.index, method="ffill", tolerance=pd.Timedelta("59min")
        )
        silver = silver.join(temp)
    silver = silver.sort_index()
    silver.index.name = "timestamp"

    SILVER_DIR.mkdir(parents=True, exist_ok=True)
    start, end = silver.index.min().date(), silver.index.max().date()
    out = SILVER_DIR / f"{COUNTRY_CODE.lower()}_silver_{start}_{end}.parquet"
    silver.to_parquet(out)

    print(f"Silver table: {silver.shape[0]} rows x {silver.shape[1]} columns")
    print(f"Range: {silver.index.min()} -> {silver.index.max()}")
    print(f"Nulls: {int(silver.isna().sum().sum())}")
    print(f"Columns: {list(silver.columns)}")
    print(f"Saved to: {out}")


if __name__ == "__main__":
    main()
