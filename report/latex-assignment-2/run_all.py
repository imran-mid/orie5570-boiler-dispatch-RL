"""
Master runner: trains TD Q-learning and DQN, generates comparison plots,
and writes experiment outputs for the report.
"""

import argparse
import json
import random
import warnings
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

warnings.filterwarnings("ignore")

from boiler_env import BoilerComplaintEnv
from td_qlearning import TabularQLearning, evaluate_random_agent
from dqn_agent import DQNAgent


ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "results"
MODELS_DIR = ROOT_DIR / "models"
CSV_NAME = "311_Service_Requests_from_2020_to_Present_20260303.csv"


def with_tag(filename, result_tag=None):
    if not result_tag:
        return filename
    p = Path(filename)
    return f"{p.stem}_{result_tag}{p.suffix}"


def set_global_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def resolve_csv_path(explicit_path=None):
    if explicit_path:
        path = Path(explicit_path).expanduser().resolve()
        if path.exists():
            return path

    candidates = [
        ROOT_DIR / CSV_NAME,
        ROOT_DIR / "data" / CSV_NAME,
        Path(CSV_NAME).resolve(),
        (Path.cwd() / "data" / CSV_NAME).resolve(),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    searched = "\n".join(f"  - {p}" for p in candidates)
    raise FileNotFoundError(
        f"Could not locate dataset {CSV_NAME}. Searched:\n{searched}"
    )


def to_serializable(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def save_results(results, output_path):
    serializable = {}
    for key, value in results.items():
        if isinstance(value, dict):
            serializable[key] = {
                sub_key: (
                    {str(k): to_serializable(v) for k, v in sub_val.items()}
                    if isinstance(sub_val, dict)
                    else [to_serializable(x) for x in sub_val]
                    if isinstance(sub_val, list)
                    else to_serializable(sub_val)
                )
                for sub_key, sub_val in value.items()
            }
        else:
            serializable[key] = to_serializable(value)

    with open(output_path, "w") as f:
        json.dump(serializable, f, indent=2)


def run_experiment(
    td_episodes=200,
    dqn_episodes=150,
    eval_episodes=30,
    seed=None,
    csv_path=None,
    use_weather=False,
    weather_path=None,
    include_temp_forecast=False,
    result_tag=None,
    small_state=False,
):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if seed is not None:
        set_global_seed(seed)
    csv_path = resolve_csv_path(csv_path)
    resolved_tag = result_tag
    if small_state:
        if resolved_tag:
            if not resolved_tag.endswith("small_state"):
                resolved_tag = f"{resolved_tag}_small_state"
        else:
            resolved_tag = "small_state"

    print(f"\nUsing dataset: {csv_path}")
    print(f"Results directory: {RESULTS_DIR}")
    print(f"Models directory: {MODELS_DIR}")

    results = {
        "meta": {
            "seed": seed,
            "csv_path": str(csv_path),
            "td_episodes": td_episodes,
            "dqn_episodes": dqn_episodes,
            "eval_episodes": eval_episodes,
            "use_weather": use_weather,
            "weather_path": str(weather_path) if weather_path else None,
            "include_temp_forecast": include_temp_forecast,
            "small_state": small_state,
            "td_config": {
                "alpha": 0.08,
                "gamma": 0.99,
                "epsilon_start": 1.0,
                "epsilon_end": 0.05,
                "epsilon_decay": 0.995,
                "lambda": 0.7,
            },
            "dqn_config": {
                "hidden_dim": 128,
                "lr": 5e-4,
                "gamma": 0.99,
                "tau": 0.005,
                "epsilon_start": 1.0,
                "epsilon_end": 0.05,
                "epsilon_decay": 0.997,
                "buffer_size": 50000,
                "batch_size": 64,
                "use_priority": True,
                "update_every": 4,
            },
        }
    }

    # ================================================================
    # 1. TABULAR Q-LEARNING
    # ================================================================
    print("\n" + "=" * 70)
    print("PHASE 1: TABULAR Q-LEARNING (TD)")
    print("=" * 70)

    train_env = BoilerComplaintEnv(
        str(csv_path),
        train_end_date="2024-12-31",
        mode="train",
        use_weather=use_weather,
        weather_path=weather_path,
        include_temp_forecast=include_temp_forecast,
        small_state=small_state,
    )
    td_agent = TabularQLearning(
        n_actions=5,
        alpha=0.08,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.995,
        lambda_=0.7,
    )
    td_agent.train(train_env, n_episodes=td_episodes)
    td_plot_path = RESULTS_DIR / with_tag("td_training_curves.png", resolved_tag)
    td_agent.plot_training(save_path=str(td_plot_path))
    td_agent.get_policy_summary()

    td_eval_rewards, td_eval_actions = td_agent.evaluate(train_env, n_episodes=eval_episodes)
    random_rewards = evaluate_random_agent(train_env, n_episodes=eval_episodes)

    test_env = BoilerComplaintEnv(
        str(csv_path),
        train_end_date="2024-12-31",
        mode="test",
        use_weather=use_weather,
        weather_path=weather_path,
        include_temp_forecast=include_temp_forecast,
        small_state=small_state,
    )
    td_backtest_rewards, td_backtest_actions = td_agent.evaluate(
        test_env, n_episodes=eval_episodes
    )
    random_backtest = evaluate_random_agent(test_env, n_episodes=eval_episodes)

    td_model_path = MODELS_DIR / with_tag("q_table.pkl", resolved_tag)
    td_agent.save(str(td_model_path))

    results["td"] = {
        "train_rewards": [float(r) for r in td_agent.episode_rewards],
        "eval_mean": float(np.mean(td_eval_rewards)),
        "eval_std": float(np.std(td_eval_rewards)),
        "eval_actions": {BoilerComplaintEnv.ACTION_NAMES[k]: v for k, v in td_eval_actions.items()},
        "backtest_mean": float(np.mean(td_backtest_rewards)),
        "backtest_std": float(np.std(td_backtest_rewards)),
        "backtest_actions": {
            BoilerComplaintEnv.ACTION_NAMES[k]: v for k, v in td_backtest_actions.items()
        },
        "q_table_size": len(td_agent.q_table),
    }
    results["random"] = {
        "train_mean": float(np.mean(random_rewards)),
        "train_std": float(np.std(random_rewards)),
        "backtest_mean": float(np.mean(random_backtest)),
        "backtest_std": float(np.std(random_backtest)),
    }

    # ================================================================
    # 2. DQN
    # ================================================================
    print("\n" + "=" * 70)
    print("PHASE 2: DQN WITH PRIORITY REPLAY")
    print("=" * 70)

    train_env2 = BoilerComplaintEnv(
        str(csv_path),
        train_end_date="2024-12-31",
        mode="train",
        use_weather=use_weather,
        weather_path=weather_path,
        include_temp_forecast=include_temp_forecast,
        small_state=small_state,
    )
    dqn_agent = DQNAgent(
        state_dim=train_env2.observation_space.shape[0],
        n_actions=5,
        hidden_dim=128,
        lr=5e-4,
        gamma=0.99,
        tau=0.005,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.997,
        buffer_size=50000,
        batch_size=64,
        use_priority=True,
    )
    dqn_agent.train(train_env2, n_episodes=dqn_episodes, update_every=4)
    dqn_plot_path = RESULTS_DIR / with_tag("dqn_training_curves.png", resolved_tag)
    dqn_agent.plot_training(save_path=str(dqn_plot_path))

    dqn_eval_rewards, dqn_eval_actions = dqn_agent.evaluate(train_env2, n_episodes=eval_episodes)
    test_env2 = BoilerComplaintEnv(
        str(csv_path),
        train_end_date="2024-12-31",
        mode="test",
        use_weather=use_weather,
        weather_path=weather_path,
        include_temp_forecast=include_temp_forecast,
        small_state=small_state,
    )
    dqn_backtest_rewards, dqn_backtest_actions = dqn_agent.evaluate(
        test_env2, n_episodes=eval_episodes
    )

    dqn_model_path = MODELS_DIR / with_tag("dqn_model.pt", resolved_tag)
    dqn_agent.save(str(dqn_model_path))

    results["dqn"] = {
        "train_rewards": [float(r) for r in dqn_agent.episode_rewards],
        "eval_mean": float(np.mean(dqn_eval_rewards)),
        "eval_std": float(np.std(dqn_eval_rewards)),
        "eval_actions": {BoilerComplaintEnv.ACTION_NAMES[k]: v for k, v in dqn_eval_actions.items()},
        "backtest_mean": float(np.mean(dqn_backtest_rewards)),
        "backtest_std": float(np.std(dqn_backtest_rewards)),
        "backtest_actions": {
            BoilerComplaintEnv.ACTION_NAMES[k]: v for k, v in dqn_backtest_actions.items()
        },
    }

    # ================================================================
    # 3. COMPARISON PLOTS
    # ================================================================
    print("\n" + "=" * 70)
    print("GENERATING COMPARISON PLOTS")
    print("=" * 70)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    td_rewards = results["td"]["train_rewards"]
    dqn_rewards = results["dqn"]["train_rewards"]
    window = min(20, max(1, min(len(td_rewards), len(dqn_rewards)) // 5))

    if window > 1:
        td_smooth = np.convolve(td_rewards, np.ones(window) / window, mode="valid")
        dqn_smooth = np.convolve(dqn_rewards, np.ones(window) / window, mode="valid")
        td_x = range(window - 1, len(td_rewards))
        dqn_x = range(window - 1, len(dqn_rewards))
    else:
        td_smooth = td_rewards
        dqn_smooth = dqn_rewards
        td_x = range(len(td_rewards))
        dqn_x = range(len(dqn_rewards))

    axes[0].plot(
        td_x,
        td_smooth,
        label="TD Q-Learning",
        color="steelblue",
        linewidth=2,
    )
    axes[0].plot(
        dqn_x,
        dqn_smooth,
        label="DQN (Priority Replay)",
        color="red",
        linewidth=2,
    )
    axes[0].axhline(
        results["random"]["train_mean"],
        color="gray",
        linestyle="--",
        label="Random Baseline",
    )
    axes[0].set_title("Training Reward (20-episode smoothed)", fontweight="bold")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Total Reward")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    methods = ["Random", "TD Q-Learn", "DQN"]
    eval_means = [
        results["random"]["train_mean"],
        results["td"]["eval_mean"],
        results["dqn"]["eval_mean"],
    ]
    eval_stds = [
        results["random"]["train_std"],
        results["td"]["eval_std"],
        results["dqn"]["eval_std"],
    ]
    colors = ["gray", "steelblue", "red"]

    bars = axes[1].bar(methods, eval_means, yerr=eval_stds, color=colors, alpha=0.8, capsize=5)
    axes[1].set_title("Evaluation Reward (Train Data)", fontweight="bold")
    axes[1].set_ylabel("Average Episode Reward")
    for bar, val in zip(bars, eval_means):
        y = val + (100 if val >= 0 else -100)
        va = "bottom" if val >= 0 else "top"
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            y,
            f"{val:.0f}",
            ha="center",
            va=va,
            fontweight="bold",
        )
    axes[1].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    comparison_training_path = RESULTS_DIR / with_tag("comparison_training.png", resolved_tag)
    plt.savefig(comparison_training_path, dpi=150, bbox_inches="tight")
    print(f"Saved {comparison_training_path}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    backtest_means = [
        results["random"]["backtest_mean"],
        results["td"]["backtest_mean"],
        results["dqn"]["backtest_mean"],
    ]
    backtest_stds = [
        results["random"]["backtest_std"],
        results["td"]["backtest_std"],
        results["dqn"]["backtest_std"],
    ]

    bars = axes[0].bar(
        methods, backtest_means, yerr=backtest_stds, color=colors, alpha=0.8, capsize=5
    )
    axes[0].set_title("Backtest Reward (2025+ Data)", fontweight="bold")
    axes[0].set_ylabel("Average Episode Reward")
    for bar, val in zip(bars, backtest_means):
        y = val + (100 if val >= 0 else -100)
        va = "bottom" if val >= 0 else "top"
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            y,
            f"{val:.0f}",
            ha="center",
            va=va,
            fontweight="bold",
        )
    axes[0].grid(True, alpha=0.3, axis="y")

    x = np.arange(5)
    width = 0.25
    action_names_short = ["Dispatch", "Schedule", "Refer", "Close", "Pre-empt"]
    td_act = results["td"]["backtest_actions"]
    dqn_act = results["dqn"]["backtest_actions"]
    td_total = max(1, sum(td_act.values()))
    dqn_total = max(1, sum(dqn_act.values()))
    td_pcts = [td_act.get(BoilerComplaintEnv.ACTION_NAMES[i], 0) / td_total * 100 for i in range(5)]
    dqn_pcts = [
        dqn_act.get(BoilerComplaintEnv.ACTION_NAMES[i], 0) / dqn_total * 100 for i in range(5)
    ]

    axes[1].bar(x - width / 2, td_pcts, width, label="TD Q-Learning", color="steelblue", alpha=0.8)
    axes[1].bar(x + width / 2, dqn_pcts, width, label="DQN", color="red", alpha=0.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(action_names_short, rotation=15)
    axes[1].set_title("Action Distribution (Backtest)", fontweight="bold")
    axes[1].set_ylabel("% of Actions")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    comparison_backtest_path = RESULTS_DIR / with_tag("comparison_backtest.png", resolved_tag)
    plt.savefig(comparison_backtest_path, dpi=150, bbox_inches="tight")
    print(f"Saved {comparison_backtest_path}")

    # ================================================================
    # 4. SUMMARY + SAVE
    # ================================================================
    print("\n" + "=" * 70)
    print("FINAL RESULTS SUMMARY")
    print("=" * 70)
    print(f"\n{'Method':<25} {'Train Eval':>15} {'Backtest':>15}")
    print("-" * 55)
    print(
        f"{'Random':<25} {results['random']['train_mean']:>12.1f} ± {results['random']['train_std']:.0f} "
        f"{results['random']['backtest_mean']:>10.1f} ± {results['random']['backtest_std']:.0f}"
    )
    print(
        f"{'TD Q-Learning':<25} {results['td']['eval_mean']:>12.1f} ± {results['td']['eval_std']:.0f} "
        f"{results['td']['backtest_mean']:>10.1f} ± {results['td']['backtest_std']:.0f}"
    )
    print(
        f"{'DQN (Priority Replay)':<25} {results['dqn']['eval_mean']:>12.1f} ± {results['dqn']['eval_std']:.0f} "
        f"{results['dqn']['backtest_mean']:>10.1f} ± {results['dqn']['backtest_std']:.0f}"
    )

    td_improve = (
        (results["td"]["backtest_mean"] - results["random"]["backtest_mean"])
        / abs(results["random"]["backtest_mean"])
        * 100
    )
    dqn_improve = (
        (results["dqn"]["backtest_mean"] - results["random"]["backtest_mean"])
        / abs(results["random"]["backtest_mean"])
        * 100
    )
    results["summary"] = {
        "td_improvement_pct": float(td_improve),
        "dqn_improvement_pct": float(dqn_improve),
    }

    print(f"\nTD improvement over random (backtest): {td_improve:+.1f}%")
    print(f"DQN improvement over random (backtest): {dqn_improve:+.1f}%")

    results_json_path = RESULTS_DIR / with_tag("results.json", resolved_tag)
    save_results(results, results_json_path)
    print(f"\nSaved {results_json_path}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Boiler RL experiments end-to-end.")
    parser.add_argument("--td-episodes", type=int, default=200)
    parser.add_argument("--dqn-episodes", type=int, default=150)
    parser.add_argument("--eval-episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--csv-path", type=str, default=None)
    parser.add_argument("--use-weather", action="store_true")
    parser.add_argument("--weather-path", type=str, default=None)
    parser.add_argument("--include-temp-forecast", action="store_true")
    parser.add_argument("--result-tag", type=str, default=None)
    parser.add_argument("--small-state", action="store_true")
    args = parser.parse_args()

    run_experiment(
        td_episodes=args.td_episodes,
        dqn_episodes=args.dqn_episodes,
        eval_episodes=args.eval_episodes,
        seed=args.seed,
        csv_path=args.csv_path,
        use_weather=args.use_weather,
        weather_path=args.weather_path,
        include_temp_forecast=args.include_temp_forecast,
        result_tag=args.result_tag,
        small_state=args.small_state,
    )
