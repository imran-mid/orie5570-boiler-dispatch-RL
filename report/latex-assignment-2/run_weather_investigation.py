"""
Run baseline vs weather-enriched experiments and summarize impact.
"""

from __future__ import annotations

import argparse
import json
from datetime import timedelta
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from agents.env_feature_agent import verify_env_features
from agents.results_audit_agent import summarize_delta
from agents.weather_data_agent import verify_weather_coverage
from run_all import ROOT_DIR, RESULTS_DIR, resolve_csv_path, run_experiment
from weather_data import ensure_weather_dataset


def plot_weather_comparison(baseline: dict, weather: dict, out_path: Path) -> None:
    methods = ["Random", "TD", "DQN"]
    base_means = [
        baseline["random"]["backtest_mean"],
        baseline["td"]["backtest_mean"],
        baseline["dqn"]["backtest_mean"],
    ]
    base_stds = [
        baseline["random"]["backtest_std"],
        baseline["td"]["backtest_std"],
        baseline["dqn"]["backtest_std"],
    ]
    weather_means = [
        weather["random"]["backtest_mean"],
        weather["td"]["backtest_mean"],
        weather["dqn"]["backtest_mean"],
    ]
    weather_stds = [
        weather["random"]["backtest_std"],
        weather["td"]["backtest_std"],
        weather["dqn"]["backtest_std"],
    ]

    x = np.arange(len(methods))
    width = 0.34
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(
        x - width / 2,
        base_means,
        width,
        yerr=base_stds,
        capsize=4,
        label="Baseline (No Weather)",
        color="#6b7280",
        alpha=0.85,
    )
    ax.bar(
        x + width / 2,
        weather_means,
        width,
        yerr=weather_stds,
        capsize=4,
        label="With Weather + Forecast Proxy",
        color="#2563eb",
        alpha=0.85,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylabel("Backtest Reward (mean ± std)")
    ax.set_title("Backtest Comparison: Baseline vs Weather Features")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")


def main(
    td_episodes: int,
    dqn_episodes: int,
    eval_episodes: int,
    seed: int | None,
    csv_path: str | None,
    weather_path: str | None,
) -> None:
    csv = resolve_csv_path(csv_path)
    complaints = pd.read_csv(csv, usecols=["Created Date"])
    complaints["Created Date"] = pd.to_datetime(complaints["Created Date"], errors="coerce")
    start_date = complaints["Created Date"].min().floor("h").date()
    end_date = (complaints["Created Date"].max().floor("h") + timedelta(days=2)).date()

    weather_out = (
        Path(weather_path).expanduser().resolve()
        if weather_path
        else ROOT_DIR / "data" / "nyc_openmeteo_hourly_weather_2020_2026.csv"
    )
    ensure_weather_dataset(weather_out, start_date=start_date, end_date=end_date)

    # Agent checkpoint 1: weather coverage validation
    weather_agent_summary = verify_weather_coverage(Path(csv), weather_out)
    print("[Agent:weather_data]", weather_agent_summary)

    # Baseline (no weather)
    baseline = run_experiment(
        td_episodes=td_episodes,
        dqn_episodes=dqn_episodes,
        eval_episodes=eval_episodes,
        seed=seed,
        csv_path=str(csv),
        use_weather=False,
        result_tag="baseline_no_weather",
    )

    # Agent checkpoint 2: environment feature integration
    env_agent_summary = verify_env_features(Path(csv), weather_out, steps=72)
    print("[Agent:env_feature]", env_agent_summary)

    # Weather-enriched experiment
    weather = run_experiment(
        td_episodes=td_episodes,
        dqn_episodes=dqn_episodes,
        eval_episodes=eval_episodes,
        seed=seed,
        csv_path=str(csv),
        use_weather=True,
        weather_path=str(weather_out),
        include_temp_forecast=True,
        result_tag="weather_features",
    )

    # Agent checkpoint 3: final audit
    audit = summarize_delta(baseline, weather)
    print("[Agent:results_audit]", audit)

    comparison_plot = RESULTS_DIR / "weather_investigation_backtest.png"
    plot_weather_comparison(baseline, weather, comparison_plot)

    summary_path = RESULTS_DIR / "weather_investigation.json"
    with open(summary_path, "w") as f:
        json.dump(
            {
                "weather_data_agent": weather_agent_summary,
                "env_feature_agent": env_agent_summary,
                "results_audit_agent": audit,
                "baseline_results_file": str(RESULTS_DIR / "results_baseline_no_weather.json"),
                "weather_results_file": str(RESULTS_DIR / "results_weather_features.json"),
                "comparison_plot": str(comparison_plot),
            },
            f,
            indent=2,
        )
    print(f"Saved weather investigation summary to {summary_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run weather feature investigation.")
    parser.add_argument("--td-episodes", type=int, default=200)
    parser.add_argument("--dqn-episodes", type=int, default=150)
    parser.add_argument("--eval-episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--csv-path", type=str, default=None)
    parser.add_argument("--weather-path", type=str, default=None)
    args = parser.parse_args()

    main(
        td_episodes=args.td_episodes,
        dqn_episodes=args.dqn_episodes,
        eval_episodes=args.eval_episodes,
        seed=args.seed,
        csv_path=args.csv_path,
        weather_path=args.weather_path,
    )
