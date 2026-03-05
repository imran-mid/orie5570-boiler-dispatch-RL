"""
Verification agent: checks environment observation wiring with weather features.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from boiler_env import BoilerComplaintEnv


def verify_env_features(csv_path: Path, weather_path: Path, steps: int = 48) -> dict:
    env = BoilerComplaintEnv(
        str(csv_path),
        train_end_date="2024-12-31",
        mode="train",
        use_weather=True,
        weather_path=str(weather_path),
        include_temp_forecast=True,
    )
    obs, _ = env.reset()
    obs_dim = int(obs.shape[0])
    has_nan = bool(np.isnan(obs).any())
    weather_samples = []

    done = False
    i = 0
    while not done and i < steps:
        action = env.action_space.sample()
        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        weather_samples.append(obs[8:].tolist())
        i += 1

    stacked = np.array(weather_samples, dtype=float)
    weather_nan_count = int(np.isnan(stacked).sum())

    return {
        "obs_dim": obs_dim,
        "expected_min_dim": 11,
        "initial_obs_nan": has_nan,
        "weather_nan_count": weather_nan_count,
        "sampled_steps": i,
        "weather_feature_means": stacked.mean(axis=0).round(3).tolist() if len(stacked) else [],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Environment feature wiring agent")
    parser.add_argument("--csv-path", required=True)
    parser.add_argument("--weather-path", required=True)
    args = parser.parse_args()

    summary = verify_env_features(Path(args.csv_path), Path(args.weather_path))
    print(summary)

    if summary["obs_dim"] < summary["expected_min_dim"] or summary["initial_obs_nan"] or summary["weather_nan_count"] > 0:
        raise SystemExit(1)
