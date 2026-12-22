"""
ENTSO-E data ingestion for GridForecast.

For a given country and time window, downloads three data families from the
ENTSO-E Transparency Platform and saves them as Parquet in a "raw" (bronze)
layer following a medallion architecture:

    data/raw/<country>/<type>/<type>_<start>_<end>.parquet

  - Actual total load              -> type "load"
  - Generation by technology type  -> type "generation"
  - Wind and solar forecast        -> type "wind_solar_forecast"
  - Day-ahead total load forecast  -> type "load_forecast"
    (ENTSO-E's official demand forecast: the baseline our model must beat)

This layer stores the raw data as it arrives from the source; cleaning and
modeling happen later on downstream layers.

Usage:
    python src/ingest.py                                  # last 7 days
    python src/ingest.py --start 2024-01-01 --end 2026-12-01   # historical backfill

entsoe-py splits long requests into monthly calls on its own, so a backfill
of a couple of years works in one run (it just takes a few minutes).

Requires:
    - A .env file at the project root with ENTSOE_API_TOKEN=<your_token>
    - The dependencies in requirements.txt installed
"""

import argparse
import os
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import find_dotenv, load_dotenv
from entsoe import EntsoePandasClient

# --- Configuration ---
COUNTRY_CODE = "ES"           # Spain
TIMEZONE = "Europe/Madrid"    # timezone of the Spanish electricity market
DAYS_BACK = 7                 # how many days back to download
RAW_DIR = Path("data/raw")    # raw (bronze) layer of the medallion architecture
TIMEOUT_S = 120               # the API can take 20+ s per month; without a timeout it can hang
ATTEMPTS = 3                  # tries per feed on network errors


def get_client() -> EntsoePandasClient:
    """Load the token from .env and create the ENTSO-E client."""
    load_dotenv(find_dotenv())
    token = os.getenv("ENTSOE_API_TOKEN")
    if not token or token == "your_token_here":
        raise SystemExit(
            "ERROR: ENTSOE_API_TOKEN not found. "
            "Copy .env.example to .env and paste your token."
        )
    return EntsoePandasClient(api_key=token, retry_count=5, timeout=TIMEOUT_S)


def date_range(start: str | None = None, end: str | None = None):
    """Return a timezone-aware (start, end) window.

    With no arguments: the last DAYS_BACK days up to now. Dates given as
    YYYY-MM-DD are read as local midnight in TIMEZONE; `end` is exclusive.
    """
    end_ts = pd.Timestamp(end, tz=TIMEZONE) if end else pd.Timestamp.now(tz=TIMEZONE)
    if start:
        start_ts = pd.Timestamp(start, tz=TIMEZONE)
    else:
        start_ts = end_ts - pd.Timedelta(days=DAYS_BACK)
    if start_ts >= end_ts:
        raise SystemExit(f"ERROR: start ({start_ts}) must be before end ({end_ts}).")
    return start_ts, end_ts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download ENTSO-E data into the raw layer.")
    parser.add_argument("--start", help="First day to download, YYYY-MM-DD (default: 7 days ago)")
    parser.add_argument("--end", help="Day after the last one, YYYY-MM-DD (default: now)")
    return parser.parse_args()


def save(df: pd.DataFrame, data_type: str, start, end) -> Path:
    """Save a DataFrame to the raw layer as Parquet.

    Path: data/raw/<country>/<type>/<type>_<start>_<end>.parquet
    Including the date range in the filename avoids overwriting previous
    downloads and keeps traceability of which period each file covers.

    Parquet needs string column names. Generation by technology arrives with
    multi-level (MultiIndex) columns, so we flatten them to a single level
    before saving.
    """
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [" - ".join(str(x) for x in col).strip(" -")
                      for col in df.columns]
    else:
        df.columns = [str(c) for c in df.columns]

    out_dir = RAW_DIR / COUNTRY_CODE.lower() / data_type
    out_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{data_type}_{start.date()}_{end.date()}.parquet"
    path = out_dir / filename
    df.to_parquet(path)
    return path


# --- Download functions (one per data family) ---

def fetch_load(client, start, end):
    """Actual total load."""
    data = client.query_load(COUNTRY_CODE, start=start, end=end)
    if isinstance(data, pd.Series):
        data = data.to_frame(name="actual_load")
    return data


def fetch_generation(client, start, end):
    """Generation by technology type."""
    return client.query_generation(COUNTRY_CODE, start=start, end=end, psr_type=None)


def fetch_wind_solar_forecast(client, start, end):
    """Wind and solar generation forecast."""
    return client.query_wind_and_solar_forecast(
        COUNTRY_CODE, start=start, end=end, psr_type=None
    )


def fetch_load_forecast(client, start, end):
    """ENTSO-E's day-ahead total load forecast (the official benchmark)."""
    data = client.query_load_forecast(COUNTRY_CODE, start=start, end=end)
    if isinstance(data, pd.Series):
        data = data.to_frame(name="Forecasted Load")
    return data


def is_temporary(error: Exception) -> bool:
    """Timeouts, rate limiting (429) and server errors (5xx) are worth retrying."""
    if isinstance(error, requests.HTTPError) and error.response is not None:
        return error.response.status_code == 429 or error.response.status_code >= 500
    return isinstance(error, requests.Timeout)


def describe(error: Exception) -> str:
    """Error type and HTTP status only: the full message can contain the API token."""
    status = getattr(getattr(error, "response", None), "status_code", None)
    return type(error).__name__ + (f" {status}" if status else "")


def fetch_with_retry(fn, client, start, end) -> pd.DataFrame:
    """Call a fetch function, retrying temporary errors (entsoe-py only retries lost connections)."""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return fn(client, start, end)
        except requests.RequestException as e:
            if attempt == ATTEMPTS or not is_temporary(e):
                raise
            print(f"  {describe(e)}, retrying ({attempt}/{ATTEMPTS - 1}) ...", flush=True)
            time.sleep(10 * attempt)


def main() -> None:
    args = parse_args()
    client = get_client()
    start, end = date_range(args.start, args.end)
    print(f"Country: {COUNTRY_CODE} | Window: {start.date()} -> {end.date()}\n")

    # (label, function, data type for the output path)
    jobs = [
        ("load", fetch_load, "load"),
        ("generation by technology", fetch_generation, "generation"),
        ("wind/solar forecast", fetch_wind_solar_forecast, "wind_solar_forecast"),
        ("day-ahead load forecast", fetch_load_forecast, "load_forecast"),
    ]

    failed = []
    for label, fn, data_type in jobs:
        print(f"Downloading {label} ...")
        try:
            df = fetch_with_retry(fn, client, start, end)
            path = save(df, data_type, start, end)
            rel = path.relative_to(RAW_DIR.parent)
            print(f"  OK  {len(df)} rows, {df.shape[1]} column(s)  ->  {rel}")
        except Exception as e:  # noqa: BLE001
            # Intentionally catch failures per job so other downloads can continue.
            print(f"  ERROR downloading {label}: {describe(e)}")
            failed.append(label)

    if failed:
        # Non-zero exit, so run_pipeline.py stops instead of training on incomplete data.
        raise SystemExit(f"Ingestion incomplete, failed: {', '.join(failed)}")
    print("\nIngestion complete.")


if __name__ == "__main__":
    main()
