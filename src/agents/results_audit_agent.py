"""
Verification agent: compares baseline and weather experiment outputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_json(path: Path) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def summarize_delta(baseline: dict, weather: dict) -> dict:
    keys = [
        ("random_backtest", baseline["random"]["backtest_mean"], weather["random"]["backtest_mean"]),
        ("td_backtest", baseline["td"]["backtest_mean"], weather["td"]["backtest_mean"]),
        ("dqn_backtest", baseline["dqn"]["backtest_mean"], weather["dqn"]["backtest_mean"]),
        ("td_vs_random_pct", baseline["summary"]["td_improvement_pct"], weather["summary"]["td_improvement_pct"]),
        ("dqn_vs_random_pct", baseline["summary"]["dqn_improvement_pct"], weather["summary"]["dqn_improvement_pct"]),
    ]
    out = {}
    for key, base, wthr in keys:
        out[key] = {
            "baseline": float(base),
            "weather": float(wthr),
            "delta": float(wthr - base),
        }
    out["weather_helped_dqn"] = out["dqn_vs_random_pct"]["delta"] > 0
    out["weather_helped_td"] = out["td_vs_random_pct"]["delta"] > 0
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Results audit agent")
    parser.add_argument("--baseline-results", required=True)
    parser.add_argument("--weather-results", required=True)
    parser.add_argument("--out-json", required=False)
    args = parser.parse_args()

    baseline = load_json(Path(args.baseline_results))
    weather = load_json(Path(args.weather_results))
    summary = summarize_delta(baseline, weather)
    print(summary)

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(summary, f, indent=2)
