"""Tests for parsing Open-Meteo responses (no network needed)."""

import numpy as np

from ingest_weather import CITIES, VARIABLE, parse_response


def _payload(times, value_for):
    return [
        {"hourly": {"time": times, VARIABLE: [value_for(name)] * len(times)}}
        for name in CITIES
    ]


def test_parse_response_builds_weighted_national_temperature():
    times = ["2026-07-01T00:00", "2026-07-01T01:00"]
    payload = _payload(times, lambda name: 30.0 if name == "madrid" else 20.0)
    df = parse_response(payload)

    assert list(df.columns) == [f"temp_{c}" for c in CITIES] + ["temp_fcst"]
    assert str(df.index.tz) == "Europe/Madrid"
    w = {name: weight for name, (_, _, weight) in CITIES.items()}
    expected = (30 * w["madrid"] + 20 * (sum(w.values()) - w["madrid"])) / sum(w.values())
    np.testing.assert_allclose(df["temp_fcst"], expected)


def test_parse_response_drops_the_ambiguous_dst_hour():
    # 2026-10-25 02:00 happens twice in Madrid (clocks go back): it is dropped.
    times = ["2026-10-25T01:00", "2026-10-25T02:00", "2026-10-25T03:00"]
    df = parse_response(_payload(times, lambda name: 15.0))
    assert len(df) == 2
