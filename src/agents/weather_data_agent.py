"""
Verification agent: validates weather data coverage and quality.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def verify_weather_coverage(complaints_csv: Path, weather_csv: Path) -> dict:
    complaints = pd.read_csv(complaints_csv, usecols=["Created Date"])
    complaints["Created Date"] = pd.to_datetime(complaints["Created Date"], errors="coerce")
    complaint_min = complaints["Created Date"].min().floor("h")
    complaint_max = complaints["Created Date"].max().floor("h")

    weather = pd.read_csv(weather_csv, parse_dates=["time"])
    weather = weather.sort_values("time")
    weather_min = weather["time"].min()
    weather_max = weather["time"].max()

    required_cols = {"temperature_c", "temp_next_24h_mean_c", "temp_next_48h_mean_c"}
    missing_cols = sorted(required_cols.difference(set(weather.columns)))

    mask = (weather["time"] >= complaint_min) & (weather["time"] <= complaint_max)
    weather_slice = weather.loc[mask, :]
    missing_temp = int(weather_slice["temperature_c"].isna().sum()) if "temperature_c" in weather_slice else -1

    return {
        "complaint_min": str(complaint_min),
        "complaint_max": str(complaint_max),
        "weather_min": str(weather_min),
        "weather_max": str(weather_max),
        "weather_rows": int(len(weather)),
        "weather_rows_in_range": int(len(weather_slice)),
        "missing_columns": missing_cols,
        "missing_temp_values_in_range": missing_temp,
        "coverage_ok": weather_min <= complaint_min and weather_max >= complaint_max,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Weather data verification agent")
    parser.add_argument("--complaints-csv", required=True)
    parser.add_argument("--weather-csv", required=True)
    args = parser.parse_args()

    summary = verify_weather_coverage(Path(args.complaints_csv), Path(args.weather_csv))
    print(summary)

    if not summary["coverage_ok"] or summary["missing_columns"] or summary["missing_temp_values_in_range"] != 0:
        raise SystemExit(1)
