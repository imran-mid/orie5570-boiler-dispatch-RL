"""
Weather data ingestion utilities for Boiler RL experiments.

Source: Open-Meteo Archive API (internet).
"""

from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd


OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


@dataclass
class WeatherConfig:
    latitude: float = 40.7128
    longitude: float = -74.0060
    timezone: str = "America/New_York"
    hourly_field: str = "temperature_2m"


def _fetch_open_meteo_archive(
    start_date: date,
    end_date: date,
    config: WeatherConfig,
) -> pd.DataFrame:
    query = {
        "latitude": config.latitude,
        "longitude": config.longitude,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "hourly": config.hourly_field,
        "timezone": config.timezone,
    }
    url = f"{OPEN_METEO_ARCHIVE_URL}?{urllib.parse.urlencode(query)}"
    with urllib.request.urlopen(url, timeout=60) as response:
        payload = json.loads(response.read().decode("utf-8"))

    hourly = payload.get("hourly", {})
    times = hourly.get("time", [])
    temps = hourly.get(config.hourly_field, [])
    if not times or not temps:
        raise ValueError(f"No hourly weather data returned for {start_date}..{end_date}")

    df = pd.DataFrame({"time": pd.to_datetime(times), "temperature_c": temps})
    df["time"] = df["time"].dt.tz_localize(None)
    return df


def fetch_hourly_temperature(
    start_date: date,
    end_date: date,
    config: WeatherConfig | None = None,
) -> pd.DataFrame:
    """
    Fetch hourly temperature data in yearly chunks to avoid large responses.
    """
    config = config or WeatherConfig()
    chunks = []

    chunk_start = start_date
    while chunk_start <= end_date:
        chunk_end = min(date(chunk_start.year, 12, 31), end_date)
        chunk = _fetch_open_meteo_archive(chunk_start, chunk_end, config)
        chunks.append(chunk)
        chunk_start = chunk_end + timedelta(days=1)

    weather = pd.concat(chunks, ignore_index=True).drop_duplicates("time")
    weather = weather.sort_values("time").reset_index(drop=True)
    return weather


def add_forecast_proxy_features(weather: pd.DataFrame) -> pd.DataFrame:
    """
    Add short-horizon forecast proxy features.

    We use realized future temperatures as an oracle upper bound for
    "next-24h" and "next-48h" mean temperature signals.
    """
    out = weather.copy()
    temp = out["temperature_c"].to_numpy(dtype=float)
    n = len(temp)
    next24 = np.zeros(n, dtype=float)
    next48 = np.zeros(n, dtype=float)

    for i in range(n):
        arr24 = temp[i + 1 : i + 25]
        arr48 = temp[i + 1 : i + 49]
        next24[i] = arr24.mean() if arr24.size > 0 else temp[i]
        next48[i] = arr48.mean() if arr48.size > 0 else temp[i]

    out["temp_next_24h_mean_c"] = next24
    out["temp_next_48h_mean_c"] = next48
    out["temp_drop_next_24h_c"] = out["temperature_c"] - out["temp_next_24h_mean_c"]
    return out


def build_weather_dataset(
    out_path: Path,
    start_date: date,
    end_date: date,
    config: WeatherConfig | None = None,
) -> pd.DataFrame:
    weather = fetch_hourly_temperature(start_date, end_date, config=config)
    weather = add_forecast_proxy_features(weather)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    weather.to_csv(out_path, index=False)
    return weather


def ensure_weather_dataset(
    out_path: Path,
    start_date: date,
    end_date: date,
    config: WeatherConfig | None = None,
) -> Path:
    if out_path.exists():
        try:
            df = pd.read_csv(out_path, parse_dates=["time"])
            min_time = df["time"].min()
            max_time = df["time"].max()
            if min_time <= pd.Timestamp(start_date) and max_time >= pd.Timestamp(end_date):
                return out_path
        except Exception:
            pass

    build_weather_dataset(out_path, start_date=start_date, end_date=end_date, config=config)
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch hourly NYC weather data from Open-Meteo.")
    parser.add_argument("--out-path", type=str, required=True)
    parser.add_argument("--start-date", type=str, required=True)
    parser.add_argument("--end-date", type=str, required=True)
    args = parser.parse_args()

    out_path = Path(args.out_path).expanduser().resolve()
    start_date = datetime.strptime(args.start_date, "%Y-%m-%d").date()
    end_date = datetime.strptime(args.end_date, "%Y-%m-%d").date()
    build_weather_dataset(out_path, start_date, end_date)
    print(f"Saved weather dataset to {out_path}")
