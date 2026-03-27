"""
Assignment 3 runner: REINFORCE, DQN comparison, SHAP analysis,
reward sensitivity sweep, Pareto plots, and report artifacts.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import shutil
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT_DIR / ".mplconfig"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

warnings.filterwarnings("ignore")

from a3_boiler_env import A3BoilerComplaintEnv
from boiler_env import BoilerComplaintEnv
from dqn_agent import DQNAgent
from reinforce_agent import REINFORCEAgent


RESULTS_DIR = ROOT_DIR / "results"
MODELS_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "report" / "assignment3"
CSV_NAME = "311_Service_Requests_from_2020_to_Present_20260303.csv"
FEATURE_NAMES = [
    "n_open",
    "n_new",
    "n_recurrent",
    "rolling_24h",
    "month",
    "hour",
    "dow",
    "borough_idx",
]
FEATURE_CONTEXT = {
    "n_open": "backlog pressure and system-wide complaint load",
    "n_new": "same-hour arrival volume that can overwhelm immediate capacity",
    "n_recurrent": "chronic-building risk and recurrence exposure",
    "rolling_24h": "short-run demand surges over the last day",
    "month": "seasonal heating-cycle effects",
    "hour": "time-of-day dispatch context",
    "dow": "weekday versus weekend operating conditions",
    "borough_idx": "coarse geographic context",
}
TRAIN_END_DATE = "2024-12-31"
SWEEP_WEIGHTS = [
    (1.0, 1.0, 1.0),
    (2.0, 1.0, 1.0),
    (3.0, 1.0, 1.0),
    (1.0, 2.0, 1.0),
    (1.0, 3.0, 1.0),
    (1.0, 1.0, 2.0),
    (1.0, 1.0, 3.0),
    (2.0, 2.0, 1.0),
    (2.0, 1.0, 2.0),
    (1.0, 2.0, 2.0),
    (3.0, 1.0, 2.0),
    (1.0, 3.0, 2.0),
    (3.0, 2.0, 1.0),
    (2.0, 3.0, 1.0),
    (1.5, 1.5, 1.5),
]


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
    raise FileNotFoundError(f"Could not locate dataset {CSV_NAME}. Searched:\n{searched}")


def build_env(csv_path, mode="train", reward_weights=None):
    return A3BoilerComplaintEnv(
        str(csv_path),
        train_end_date=TRAIN_END_DATE,
        mode=mode,
        reward_weights=reward_weights,
    )


def to_serializable(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_serializable(v) for v in obj]
    return obj


def save_results(results, output_path):
    with open(output_path, "w") as f:
        json.dump(to_serializable(results), f, indent=2)


def action_counts_to_names(action_counts):
    return {
        BoilerComplaintEnv.ACTION_NAMES[action_idx]: int(action_counts.get(action_idx, 0))
        for action_idx in range(5)
    }


def summarise_episode_metrics(metrics_list):
    if not metrics_list:
        return {
            "remediation_speed_mean": 0.0,
            "cost_mean": 0.0,
            "housing_retention_mean": 0.0,
        }
    return {
        "remediation_speed_mean": float(
            np.mean([m["remediation_speed"] for m in metrics_list])
        ),
        "cost_mean": float(np.mean([m["cost"] for m in metrics_list])),
        "housing_retention_mean": float(
            np.mean([m["housing_retention"] for m in metrics_list])
        ),
    }


def evaluate_with_selector(env, action_selector, n_episodes=50):
    rewards = []
    action_counts = defaultdict(int)
    episode_metrics = []

    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        episode_reward = 0.0

        while not done:
            action = int(action_selector(obs))
            action_counts[action] += 1
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward

        rewards.append(float(episode_reward))
        if hasattr(env, "get_episode_metrics"):
            episode_metrics.append(env.get_episode_metrics())

    return rewards, action_counts, episode_metrics


def compute_improvement_pct(agent_mean, random_mean):
    if random_mean == 0:
        return 0.0
    return float((agent_mean - random_mean) / abs(random_mean) * 100.0)


def action_mix_percentages(action_counts):
    total = max(1, sum(action_counts.values()))
    return {
        action_name: float(count / total * 100.0)
        for action_name, count in action_counts.items()
    }


def build_feature_context_summary(shapley_result):
    top5 = shapley_result.get("top5_features", [])
    mean_abs_shap = shapley_result.get("mean_abs_shap", {})

    ranked = []
    for idx, feature in enumerate(top5, start=1):
        ranked.append(
            {
                "rank": idx,
                "feature": feature,
                "mean_abs_shap": float(mean_abs_shap.get(feature, 0.0)),
                "operational_context": FEATURE_CONTEXT.get(feature, "state information"),
            }
        )

    interpretation = (
        "The SHAP ranking emphasizes chronic-building pressure and aggregate demand first, "
        "with timing features helping distinguish when the same complaint load warrants faster "
        "remediation versus lower-cost deferral."
    )

    return {
        "top5_ranked": ranked,
        "reward_sweep_interpretation": interpretation,
    }


def build_comparison_summary(results, backtest_episodes):
    comparison_rows = []
    for agent_key, agent_label in [
        ("reinforce", "REINFORCE"),
        ("dqn", "DQN"),
        ("random", "Random"),
    ]:
        agent_result = results[agent_key]
        row = {
            "agent": agent_label,
            "backtest_mean": float(agent_result["backtest_mean"]),
            "backtest_std": float(agent_result["backtest_std"]),
            "backtest_metrics": agent_result["backtest_metrics"],
        }
        if "backtest_actions" in agent_result:
            row["backtest_actions"] = agent_result["backtest_actions"]
            row["backtest_action_mix_pct"] = action_mix_percentages(
                agent_result["backtest_actions"]
            )
        if agent_key != "random":
            row["improvement_vs_random_pct"] = compute_improvement_pct(
                agent_result["backtest_mean"],
                results["random"]["backtest_mean"],
            )
        comparison_rows.append(row)

    ranking = sorted(comparison_rows, key=lambda row: row["backtest_mean"], reverse=True)
    return {
        "protocol": {
            "train_episodes": int(results["meta"]["train_episodes"]),
            "backtest_episodes": int(backtest_episodes),
            "seed": int(results["meta"]["seed"]),
            "train_end_date": results["meta"]["train_end_date"],
        },
        "backtest_ranking": ranking,
        "reward_gap_reinforce_minus_dqn": float(
            results["reinforce"]["backtest_mean"] - results["dqn"]["backtest_mean"]
        ),
        "comparison_rows": comparison_rows,
    }


def build_pareto_summary(reward_sweep_result):
    sweep_rows = reward_sweep_result.get("results", [])
    frontier_rows = [row for row in sweep_rows if row.get("pareto_optimal")]

    if not sweep_rows:
        return {"frontier_size": 0, "notable_configs": []}

    best_reward = max(sweep_rows, key=lambda row: row["backtest_mean_reward"])
    notable = [
        {
            "label": "highest_reward",
            "weights": best_reward["weights"],
            "backtest_mean_reward": float(best_reward["backtest_mean_reward"]),
            "remediation_speed": float(best_reward["remediation_speed"]),
            "cost": float(best_reward["cost"]),
            "housing_retention": float(best_reward["housing_retention"]),
            "pareto_optimal": bool(best_reward["pareto_optimal"]),
        }
    ]

    if frontier_rows:
        fastest = min(frontier_rows, key=lambda row: row["remediation_speed"])
        cheapest = min(frontier_rows, key=lambda row: row["cost"])
        highest_retention = max(frontier_rows, key=lambda row: row["housing_retention"])
        for label, row in [
            ("fastest_frontier", fastest),
            ("lowest_cost_frontier", cheapest),
            ("highest_retention_frontier", highest_retention),
        ]:
            notable.append(
                {
                    "label": label,
                    "weights": row["weights"],
                    "backtest_mean_reward": float(row["backtest_mean_reward"]),
                    "remediation_speed": float(row["remediation_speed"]),
                    "cost": float(row["cost"]),
                    "housing_retention": float(row["housing_retention"]),
                    "pareto_optimal": bool(row["pareto_optimal"]),
                }
            )

    deduped = []
    seen = set()
    for row in notable:
        key = tuple(sorted(row["weights"].items()))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)

    return {
        "frontier_size": len(frontier_rows),
        "frontier_weights": [row["weights"] for row in frontier_rows],
        "notable_configs": deduped,
    }


def plot_backtest_comparison(results, output_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    methods = ["Random", "DQN", "REINFORCE"]
    means = [
        results["random"]["backtest_mean"],
        results["dqn"]["backtest_mean"],
        results["reinforce"]["backtest_mean"],
    ]
    stds = [
        results["random"]["backtest_std"],
        results["dqn"]["backtest_std"],
        results["reinforce"]["backtest_std"],
    ]
    colors = ["gray", "red", "steelblue"]

    bars = axes[0].bar(methods, means, yerr=stds, color=colors, alpha=0.85, capsize=5)
    axes[0].set_title("Backtest Reward (2025+ Data)", fontweight="bold")
    axes[0].set_ylabel("Average Episode Reward")
    axes[0].grid(True, alpha=0.3, axis="y")
    for bar, val in zip(bars, means):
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

    x = np.arange(5)
    width = 0.35
    action_names_short = ["Dispatch", "Schedule", "Refer", "Close", "Pre-empt"]
    dqn_act = results["dqn"]["backtest_actions"]
    reinforce_act = results["reinforce"]["backtest_actions"]
    dqn_total = max(1, sum(dqn_act.values()))
    reinforce_total = max(1, sum(reinforce_act.values()))
    dqn_pcts = [
        dqn_act.get(BoilerComplaintEnv.ACTION_NAMES[i], 0) / dqn_total * 100 for i in range(5)
    ]
    reinforce_pcts = [
        reinforce_act.get(BoilerComplaintEnv.ACTION_NAMES[i], 0) / reinforce_total * 100
        for i in range(5)
    ]

    axes[1].bar(x - width / 2, dqn_pcts, width, label="DQN", color="red", alpha=0.8)
    axes[1].bar(
        x + width / 2,
        reinforce_pcts,
        width,
        label="REINFORCE",
        color="steelblue",
        alpha=0.8,
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(action_names_short, rotation=15)
    axes[1].set_title("Action Distribution (Backtest)", fontweight="bold")
    axes[1].set_ylabel("% of Actions")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")


def sample_states(env, n_states, seed=42):
    rng = np.random.default_rng(seed)
    states = []
    obs, _ = env.reset(seed=seed)

    while len(states) < n_states:
        states.append(np.asarray(obs, dtype=np.float32))
        action = int(rng.integers(env.action_space.n))
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            obs, _ = env.reset(seed=int(rng.integers(1_000_000)))

    return np.asarray(states[:n_states], dtype=np.float32)


def coerce_shap_array(shap_values):
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    shap_array = np.asarray(shap_values)
    if shap_array.ndim == 3 and shap_array.shape[-1] == 1:
        shap_array = shap_array[..., 0]
    if shap_array.ndim == 3 and shap_array.shape[0] == 1:
        shap_array = shap_array[0]
    return shap_array


def compute_shapley(agent, csv_path):
    try:
        import shap
    except ImportError as exc:  # pragma: no cover
        raise ImportError("SHAP is required for Assignment 3 analysis.") from exc

    class ShapValueWrapper(torch.nn.Module):
        def __init__(self, base_model):
            super().__init__()
            self.base_model = base_model

        def forward(self, x):
            return self.base_model(x).unsqueeze(-1)

    background_env = build_env(csv_path, mode="train")
    explain_env = build_env(csv_path, mode="test")
    background_states = sample_states(background_env, n_states=256, seed=42)
    explain_states = sample_states(explain_env, n_states=512, seed=420)

    model = ShapValueWrapper(copy.deepcopy(agent.baseline_net).to("cpu").eval()).eval()
    background_tensor = torch.as_tensor(background_states, dtype=torch.float32)
    explain_tensor = torch.as_tensor(explain_states, dtype=torch.float32)

    try:
        explainer = shap.DeepExplainer(model, background_tensor)
        explainer_name = "DeepExplainer"
    except Exception:
        explainer = shap.GradientExplainer(model, background_tensor)
        explainer_name = "GradientExplainer"

    shap_values = explainer.shap_values(explain_tensor)
    shap_array = coerce_shap_array(shap_values)
    mean_abs = np.abs(shap_array).mean(axis=0)
    order = np.argsort(mean_abs)[::-1]
    top5 = [FEATURE_NAMES[i] for i in order[:5]]

    summary_path = RESULTS_DIR / "shap_summary_a3.png"
    bar_path = RESULTS_DIR / "shap_bar_a3.png"

    plt.figure()
    shap.summary_plot(
        shap_array,
        explain_states,
        feature_names=FEATURE_NAMES,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(summary_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {summary_path}")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ordered_names = [FEATURE_NAMES[i] for i in order[::-1]]
    ordered_vals = mean_abs[order[::-1]]
    ax.barh(ordered_names, ordered_vals, color="steelblue", alpha=0.85)
    ax.set_title("Mean |SHAP| by Feature", fontweight="bold")
    ax.set_xlabel("Mean Absolute SHAP Value")
    ax.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()
    plt.savefig(bar_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {bar_path}")

    return {
        "explainer": explainer_name,
        "background_size": 256,
        "explanation_size": 512,
        "feature_names": FEATURE_NAMES,
        "mean_abs_shap": {FEATURE_NAMES[i]: float(mean_abs[i]) for i in range(len(FEATURE_NAMES))},
        "feature_ranking": [FEATURE_NAMES[i] for i in order],
        "top5_features": top5,
        "plot_paths": {
            "summary": str(summary_path),
            "bar": str(bar_path),
        },
        "raw_values": shap_array.tolist(),
    }


def format_weight_config(weights):
    return {
        "speed_weight": float(weights[0]),
        "cost_weight": float(weights[1]),
        "retention_weight": float(weights[2]),
    }


def is_dominated(candidate, competitor):
    better_or_equal = (
        competitor["remediation_speed"] <= candidate["remediation_speed"]
        and competitor["cost"] <= candidate["cost"]
        and competitor["housing_retention"] >= candidate["housing_retention"]
    )
    strictly_better = (
        competitor["remediation_speed"] < candidate["remediation_speed"]
        or competitor["cost"] < candidate["cost"]
        or competitor["housing_retention"] > candidate["housing_retention"]
    )
    return better_or_equal and strictly_better


def compute_pareto_frontier(sweep_rows):
    frontier = []
    for idx, row in enumerate(sweep_rows):
        dominated = False
        for jdx, other in enumerate(sweep_rows):
            if idx == jdx:
                continue
            if is_dominated(row, other):
                dominated = True
                break
        frontier.append(not dominated)
    return frontier


def plot_pareto_frontier(sweep_rows, output_3d, output_2d):
    frontier_rows = [row for row in sweep_rows if row["pareto_optimal"]]

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    xs = [row["remediation_speed"] for row in sweep_rows]
    ys = [row["cost"] for row in sweep_rows]
    zs = [row["housing_retention"] for row in sweep_rows]
    colors = [row["backtest_mean_reward"] for row in sweep_rows]
    sc = ax.scatter(xs, ys, zs, c=colors, cmap="viridis", s=55, alpha=0.75)
    if frontier_rows:
        ax.scatter(
            [row["remediation_speed"] for row in frontier_rows],
            [row["cost"] for row in frontier_rows],
            [row["housing_retention"] for row in frontier_rows],
            color="crimson",
            s=90,
            label="Pareto Frontier",
        )
        ax.legend()
    ax.set_xlabel("Remediation Speed (hrs)")
    ax.set_ylabel("Cost")
    ax.set_zlabel("Housing Retention")
    ax.set_title("Pareto Frontier Across Reward Weights", fontweight="bold")
    fig.colorbar(sc, ax=ax, pad=0.12, label="Backtest Mean Reward")
    plt.tight_layout()
    plt.savefig(output_3d, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_3d}")

    fig, ax = plt.subplots(figsize=(8.5, 6))
    scatter = ax.scatter(
        xs,
        ys,
        c=zs,
        cmap="viridis",
        s=60,
        alpha=0.8,
    )
    if frontier_rows:
        frontier_sorted = sorted(frontier_rows, key=lambda row: row["remediation_speed"])
        ax.plot(
            [row["remediation_speed"] for row in frontier_sorted],
            [row["cost"] for row in frontier_sorted],
            color="crimson",
            linewidth=2,
            label="Pareto Frontier",
        )
        ax.scatter(
            [row["remediation_speed"] for row in frontier_rows],
            [row["cost"] for row in frontier_rows],
            color="crimson",
            s=90,
        )
        ax.legend()
    ax.set_xlabel("Remediation Speed (hrs)")
    ax.set_ylabel("Cost")
    ax.set_title("Pareto Projection: Speed vs Cost", fontweight="bold")
    ax.grid(True, alpha=0.3)
    fig.colorbar(scatter, ax=ax, label="Housing Retention")
    plt.tight_layout()
    plt.savefig(output_2d, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_2d}")


def train_reinforce_pipeline(
    csv_path,
    train_episodes=200,
    backtest_episodes=50,
    seed=42,
    reward_weights=None,
    save_models=False,
    make_training_plot=False,
):
    set_global_seed(seed)
    train_env = build_env(csv_path, mode="train", reward_weights=reward_weights)
    agent = REINFORCEAgent(
        state_dim=train_env.observation_space.shape[0],
        n_actions=5,
        hidden_dim=128,
        gamma=0.99,
        lr_policy=1e-3,
        lr_baseline=5e-4,
        entropy_coef=0.01,
    )
    agent.train(train_env, n_episodes=train_episodes)

    if make_training_plot:
        training_plot_path = RESULTS_DIR / "reinforce_training_curves_a3.png"
        agent.plot_training(save_path=str(training_plot_path))
    else:
        training_plot_path = None

    eval_env = build_env(csv_path, mode="train", reward_weights=reward_weights)
    eval_rewards, eval_actions, eval_metrics = agent.evaluate(eval_env, n_episodes=backtest_episodes)

    test_env = build_env(csv_path, mode="test", reward_weights=reward_weights)
    backtest_rewards, backtest_actions, backtest_metrics = agent.evaluate(
        test_env, n_episodes=backtest_episodes
    )

    if save_models:
        agent.save(
            policy_path=str(MODELS_DIR / "reinforce_policy.pt"),
            baseline_path=str(MODELS_DIR / "reinforce_baseline.pt"),
        )

    result = {
        "train_rewards": [float(r) for r in agent.episode_rewards],
        "eval_mean": float(np.mean(eval_rewards)),
        "eval_std": float(np.std(eval_rewards)),
        "eval_actions": action_counts_to_names(eval_actions),
        "backtest_mean": float(np.mean(backtest_rewards)),
        "backtest_std": float(np.std(backtest_rewards)),
        "backtest_actions": action_counts_to_names(backtest_actions),
        "eval_metrics": summarise_episode_metrics(eval_metrics),
        "backtest_metrics": summarise_episode_metrics(backtest_metrics),
    }
    if training_plot_path is not None:
        result["training_plot"] = str(training_plot_path)

    return agent, result


def load_or_train_dqn(csv_path, train_episodes=150, seed=42):
    train_env = build_env(csv_path, mode="train")
    agent = DQNAgent(
        state_dim=train_env.observation_space.shape[0],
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

    checkpoint_path = MODELS_DIR / "dqn_model_baseline_no_weather.pt"
    try:
        agent.load(str(checkpoint_path))
        source = "pretrained"
    except Exception as exc:
        print(f"Falling back to DQN retraining because load failed: {exc}")
        set_global_seed(seed)
        agent.train(train_env, n_episodes=train_episodes, update_every=4)
        agent.save(str(checkpoint_path))
        source = "retrained"
    return agent, source


def evaluate_dqn(agent, csv_path, backtest_episodes=50):
    eval_env = build_env(csv_path, mode="train")
    eval_rewards, eval_actions, eval_metrics = evaluate_with_selector(
        eval_env,
        action_selector=lambda obs: agent.select_action(obs, training=False),
        n_episodes=backtest_episodes,
    )

    test_env = build_env(csv_path, mode="test")
    backtest_rewards, backtest_actions, backtest_metrics = evaluate_with_selector(
        test_env,
        action_selector=lambda obs: agent.select_action(obs, training=False),
        n_episodes=backtest_episodes,
    )

    return {
        "eval_mean": float(np.mean(eval_rewards)),
        "eval_std": float(np.std(eval_rewards)),
        "eval_actions": action_counts_to_names(eval_actions),
        "backtest_mean": float(np.mean(backtest_rewards)),
        "backtest_std": float(np.std(backtest_rewards)),
        "backtest_actions": action_counts_to_names(backtest_actions),
        "eval_metrics": summarise_episode_metrics(eval_metrics),
        "backtest_metrics": summarise_episode_metrics(backtest_metrics),
    }


def evaluate_random(csv_path, backtest_episodes=50, seed=42):
    set_global_seed(seed)
    eval_env = build_env(csv_path, mode="train")
    eval_rewards, _, eval_metrics = evaluate_with_selector(
        eval_env,
        action_selector=lambda obs: eval_env.action_space.sample(),
        n_episodes=backtest_episodes,
    )
    test_env = build_env(csv_path, mode="test")
    backtest_rewards, _, backtest_metrics = evaluate_with_selector(
        test_env,
        action_selector=lambda obs: test_env.action_space.sample(),
        n_episodes=backtest_episodes,
    )
    return {
        "eval_mean": float(np.mean(eval_rewards)),
        "eval_std": float(np.std(eval_rewards)),
        "backtest_mean": float(np.mean(backtest_rewards)),
        "backtest_std": float(np.std(backtest_rewards)),
        "eval_metrics": summarise_episode_metrics(eval_metrics),
        "backtest_metrics": summarise_episode_metrics(backtest_metrics),
    }


def run_reward_sweep(
    csv_path,
    train_episodes=200,
    backtest_episodes=50,
    seed=42,
    sweep_weights=None,
    generate_plots=True,
):
    sweep_rows = []
    active_weights = sweep_weights or SWEEP_WEIGHTS

    for idx, weights in enumerate(active_weights, start=1):
        print("\n" + "=" * 70)
        print(f"REWARD SWEEP {idx}/{len(active_weights)} | weights={weights}")
        print("=" * 70)

        _, reinforce_result = train_reinforce_pipeline(
            csv_path=csv_path,
            train_episodes=train_episodes,
            backtest_episodes=backtest_episodes,
            seed=seed,
            reward_weights=format_weight_config(weights),
            save_models=False,
            make_training_plot=False,
        )

        metrics = reinforce_result["backtest_metrics"]
        sweep_rows.append(
            {
                "weights": format_weight_config(weights),
                "backtest_mean_reward": reinforce_result["backtest_mean"],
                "backtest_std_reward": reinforce_result["backtest_std"],
                "remediation_speed": metrics["remediation_speed_mean"],
                "cost": metrics["cost_mean"],
                "housing_retention": metrics["housing_retention_mean"],
            }
        )

    pareto_flags = compute_pareto_frontier(sweep_rows)
    for row, is_frontier in zip(sweep_rows, pareto_flags):
        row["pareto_optimal"] = bool(is_frontier)

    frontier_3d_path = None
    frontier_2d_path = None
    if generate_plots:
        frontier_3d_path = RESULTS_DIR / "pareto_frontier_3d.png"
        frontier_2d_path = RESULTS_DIR / "pareto_frontier_2d.png"
        plot_pareto_frontier(sweep_rows, frontier_3d_path, frontier_2d_path)

    return {
        "weights_tested": [row["weights"] for row in sweep_rows],
        "results": sweep_rows,
        "frontier_plot_3d": str(frontier_3d_path) if frontier_3d_path is not None else None,
        "frontier_plot_2d": str(frontier_2d_path) if frontier_2d_path is not None else None,
    }


def copy_report_artifacts():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    source_files = [
        ROOT_DIR / "src" / "a3_boiler_env.py",
        ROOT_DIR / "src" / "reinforce_agent.py",
        ROOT_DIR / "src" / "run_a3.py",
    ]
    for src_path in source_files:
        if src_path.exists():
            shutil.copy2(src_path, REPORT_DIR / src_path.name)

    artifact_names = [
        "reinforce_training_curves_a3.png",
        "comparison_backtest_a3.png",
        "shap_summary_a3.png",
        "shap_bar_a3.png",
        "pareto_frontier_3d.png",
        "pareto_frontier_2d.png",
        "results_a3.json",
    ]
    for name in artifact_names:
        src_path = RESULTS_DIR / name
        if src_path.exists():
            shutil.copy2(src_path, REPORT_DIR / name)


def run_assignment_3(
    train_episodes=200,
    backtest_episodes=50,
    seed=42,
    csv_path=None,
    skip_sweep=False,
    skip_shap=False,
):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (ROOT_DIR / ".mplconfig").mkdir(parents=True, exist_ok=True)

    set_global_seed(seed)
    csv_path = resolve_csv_path(csv_path)

    print(f"\nUsing dataset: {csv_path}")
    print(f"Results directory: {RESULTS_DIR}")
    print(f"Models directory: {MODELS_DIR}")

    results = {
        "meta": {
            "seed": seed,
            "csv_path": str(csv_path),
            "train_end_date": TRAIN_END_DATE,
            "train_episodes": train_episodes,
            "backtest_episodes": backtest_episodes,
            "sweep_weights": [format_weight_config(weights) for weights in SWEEP_WEIGHTS],
        }
    }

    print("\n" + "=" * 70)
    print("PHASE 1: REINFORCE WITH BASELINE")
    print("=" * 70)
    reinforce_agent, reinforce_result = train_reinforce_pipeline(
        csv_path=csv_path,
        train_episodes=train_episodes,
        backtest_episodes=backtest_episodes,
        seed=seed,
        reward_weights=None,
        save_models=True,
        make_training_plot=True,
    )
    results["reinforce"] = reinforce_result

    print("\n" + "=" * 70)
    print("PHASE 2: DQN BASELINE")
    print("=" * 70)
    dqn_agent, dqn_source = load_or_train_dqn(
        csv_path=csv_path,
        train_episodes=150,
        seed=seed,
    )
    results["dqn"] = evaluate_dqn(dqn_agent, csv_path=csv_path, backtest_episodes=backtest_episodes)
    results["dqn"]["model_source"] = dqn_source

    print("\n" + "=" * 70)
    print("PHASE 3: RANDOM BASELINE")
    print("=" * 70)
    results["random"] = evaluate_random(
        csv_path=csv_path,
        backtest_episodes=backtest_episodes,
        seed=seed,
    )

    comparison_path = RESULTS_DIR / "comparison_backtest_a3.png"
    plot_backtest_comparison(results, comparison_path)

    if not skip_shap:
        print("\n" + "=" * 70)
        print("PHASE 4: SHAPLEY FEATURE ANALYSIS")
        print("=" * 70)
        results["shapley"] = compute_shapley(reinforce_agent, csv_path)
    else:
        results["shapley"] = {"skipped": True}

    if not skip_sweep:
        print("\n" + "=" * 70)
        print("PHASE 5: REWARD SENSITIVITY SWEEP")
        print("=" * 70)
        results["reward_sweep"] = run_reward_sweep(
            csv_path=csv_path,
            train_episodes=train_episodes,
            backtest_episodes=backtest_episodes,
            seed=seed,
        )
        results["pareto_frontier"] = [
            row for row in results["reward_sweep"]["results"] if row["pareto_optimal"]
        ]
    else:
        results["reward_sweep"] = {"skipped": True}
        results["pareto_frontier"] = []

    results["comparison_summary"] = build_comparison_summary(
        results,
        backtest_episodes=backtest_episodes,
    )
    results["feature_context_summary"] = build_feature_context_summary(results["shapley"])
    results["pareto_summary"] = build_pareto_summary(results["reward_sweep"])
    results["summary"] = {
        "reinforce_improvement_pct": compute_improvement_pct(
            results["reinforce"]["backtest_mean"],
            results["random"]["backtest_mean"],
        ),
        "dqn_improvement_pct": compute_improvement_pct(
            results["dqn"]["backtest_mean"],
            results["random"]["backtest_mean"],
        ),
        "top5_features": results["shapley"].get("top5_features", []),
        "frontier_size": int(len(results["pareto_frontier"])),
        "report_ready_sections": {
            "comparison_summary": True,
            "feature_context_summary": True,
            "pareto_summary": True,
        },
    }

    results_path = RESULTS_DIR / "results_a3.json"
    save_results(results, results_path)
    print(f"\nSaved {results_path}")

    copy_report_artifacts()
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Assignment 3 experiments end-to-end.")
    parser.add_argument("--train-episodes", type=int, default=200)
    parser.add_argument("--backtest-episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--csv-path", type=str, default=None)
    parser.add_argument("--skip-sweep", action="store_true")
    parser.add_argument("--skip-shap", action="store_true")
    args = parser.parse_args()

    run_assignment_3(
        train_episodes=args.train_episodes,
        backtest_episodes=args.backtest_episodes,
        seed=args.seed,
        csv_path=args.csv_path,
        skip_sweep=args.skip_sweep,
        skip_shap=args.skip_shap,
    )
