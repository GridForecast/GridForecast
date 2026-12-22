"""
Weather ingestion for GridForecast: day-ahead temperature forecasts for Spain.

Electricity demand depends strongly on temperature (heating in winter, air
conditioning in summer). To use temperature in a *day-ahead* model without
cheating, we need what the weather forecast said the day before, not the
temperature that was later measured. Open-Meteo's Previous Model Runs API
archives exactly that: `temperature_2m_previous_day1` is the value forecast
about 24 h before each hour.

We download it for Spain's largest metropolitan areas and combine them into a
single population-weighted national temperature, saved to the raw layer:

    data/raw/es/weather/weather_<start>_<end>.parquet   (hourly, Europe/Madrid)

Usage:
    python src/ingest_weather.py                                  # last 7 days
    python src/ingest_weather.py --start 2024-01-01 --end 2026-12-01

Data: Open-Meteo (https://open-meteo.com), free for non-commercial use,
CC BY 4.0 attribution. Archived previous runs start in 2024 for most models.
No API key needed.
"""

import argparse
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

API_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
VARIABLE = "temperature_2m_previous_day1"
TIMEZONE = "Europe/Madrid"
RAW_DIR = Path("data/raw/es/weather")
DAYS_BACK = 7

# Largest metropolitan areas, weighted by approximate population (millions).
# A national temperature weighted by where people live tracks demand better
# than a plain average over the territory.
CITIES = {
    "madrid": (40.42, -3.70, 6.8),
    "barcelona": (41.39, 2.17, 5.6),
    "valencia": (39.47, -0.38, 1.6),
    "sevilla": (37.39, -5.98, 1.5),
    "bilbao": (43.26, -2.93, 1.0),
    "zaragoza": (41.65, -0.88, 0.8),
}


def make_session() -> requests.Session:
    """HTTP session that retries dropped connections, rate limits and server errors.

    A multi-year download makes a dozen requests; without retries a single
    network hiccup would throw away the whole run.
    """
    retry = Retry(total=6, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504))
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def fetch_chunk(
    session: requests.Session, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    """Hourly day-ahead temperature forecast for every city, for [start, end]."""
    params = {
        "latitude": ",".join(str(lat) for lat, _, _ in CITIES.values()),
        "longitude": ",".join(str(lon) for _, lon, _ in CITIES.values()),
        "hourly": VARIABLE,
        "start_date": start.strftime("%Y-%m-%d"),
        "end_date": end.strftime("%Y-%m-%d"),
        "timezone": TIMEZONE,
    }
    response = session.get(API_URL, params=params, timeout=(10, 60))
    response.raise_for_status()
    return parse_response(response.json())


def parse_response(payload: dict | list) -> pd.DataFrame:
    """Turn Open-Meteo's JSON (one object per location) into one column per city."""
    locations = payload if isinstance(payload, list) else [payload]
    if len(locations) != len(CITIES):
        raise ValueError(f"Expected {len(CITIES)} locations, got {len(locations)}")
    columns = {}
    for name, loc in zip(CITIES, locations, strict=True):
        hourly = loc["hourly"]
        index = pd.to_datetime(hourly["time"])
        columns[f"temp_{name}"] = pd.Series(hourly[VARIABLE], index=index, dtype=float)
    df = pd.DataFrame(columns)
    # Open-Meteo returns local wall-clock times; attach the timezone, dropping the
    # duplicated/missing hour at DST changes instead of guessing.
    df.index = df.index.tz_localize(TIMEZONE, ambiguous="NaT", nonexistent="NaT")
    df = df[df.index.notna()]
    df["temp_fcst"] = weighted_temperature(df)
    df.index.name = "timestamp"
    return df


def weighted_temperature(df: pd.DataFrame) -> pd.Series:
    """Population-weighted mean over the cities that have a value at each hour."""
    weights = pd.Series({f"temp_{name}": w for name, (_, _, w) in CITIES.items()})
    temps = df[weights.index]
    present = temps.notna()
    return (temps.fillna(0) * weights).sum(axis=1) / (present * weights).sum(axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download day-ahead temperature forecasts.")
    parser.add_argument("--start", help="First day, YYYY-MM-DD (default: 7 days ago)")
    parser.add_argument("--end", help="Last day, YYYY-MM-DD, inclusive (default: today)")
    args = parser.parse_args()

    end = pd.Timestamp(args.end) if args.end else pd.Timestamp.now(tz=TIMEZONE).normalize()
    start = pd.Timestamp(args.start) if args.start else end - pd.Timedelta(days=DAYS_BACK)
    end, start = end.tz_localize(None), start.tz_localize(None)

    # One request per quarter keeps each response small and retries cheap.
    session = make_session()
    chunks = []
    for chunk_start in pd.date_range(start, end, freq="QS").union([start]):
        chunk_end = min(chunk_start + pd.offsets.QuarterEnd(0), end)
        if chunk_start > chunk_end:
            continue
        print(f"Downloading {chunk_start.date()} -> {chunk_end.date()} ...")
        chunks.append(fetch_chunk(session, chunk_start, chunk_end))

    df = pd.concat(chunks)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / f"weather_{start.date()}_{end.date()}.parquet"
    df.to_parquet(path)
    print(f"OK  {len(df)} hourly rows, {int(df['temp_fcst'].isna().sum())} missing -> {path}")


if __name__ == "__main__":
    main()
