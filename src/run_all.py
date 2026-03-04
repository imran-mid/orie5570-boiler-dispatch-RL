"""
Master runner: trains both TD Q-Learning and DQN, generates comparison plots,
and outputs all results for the report.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict
import json
import warnings
warnings.filterwarnings('ignore')

from boiler_env import BoilerComplaintEnv
from td_qlearning import TabularQLearning, evaluate_random_agent
from dqn_agent import DQNAgent

CSV_PATH = "311_Service_Requests_from_2020_to_Present_20260303.csv"


def run_experiment():
    results = {}

    # ================================================================
    # 1. TABULAR Q-LEARNING
    # ================================================================
    print("\n" + "="*70)
    print("PHASE 1: TABULAR Q-LEARNING (TD)")
    print("="*70)

    train_env = BoilerComplaintEnv(CSV_PATH, train_end_date="2024-12-31", mode="train")
    td_agent = TabularQLearning(
        n_actions=5, alpha=0.1, gamma=0.99,
        epsilon_start=1.0, epsilon_end=0.05, epsilon_decay=0.99
    )
    td_agent.train(train_env, n_episodes=150)
    td_agent.plot_training(save_path="td_training_curves.png")
    td_policy = td_agent.get_policy_summary()

    # Evaluate
    td_eval_rewards, td_eval_actions = td_agent.evaluate(train_env, n_episodes=30)

    # Random baseline
    random_rewards = evaluate_random_agent(train_env, n_episodes=30)

    # Backtest
    test_env = BoilerComplaintEnv(CSV_PATH, train_end_date="2024-12-31", mode="test")
    td_backtest_rewards, td_backtest_actions = td_agent.evaluate(test_env, n_episodes=30)
    random_backtest = evaluate_random_agent(test_env, n_episodes=30)

    td_agent.save("q_table.pkl")

    results['td'] = {
        'train_rewards': td_agent.episode_rewards,
        'eval_mean': float(np.mean(td_eval_rewards)),
        'eval_std': float(np.std(td_eval_rewards)),
        'eval_actions': {BoilerComplaintEnv.ACTION_NAMES[k]: v for k, v in td_eval_actions.items()},
        'backtest_mean': float(np.mean(td_backtest_rewards)),
        'backtest_std': float(np.std(td_backtest_rewards)),
        'backtest_actions': {BoilerComplaintEnv.ACTION_NAMES[k]: v for k, v in td_backtest_actions.items()},
        'q_table_size': len(td_agent.q_table),
    }
    results['random'] = {
        'train_mean': float(np.mean(random_rewards)),
        'train_std': float(np.std(random_rewards)),
        'backtest_mean': float(np.mean(random_backtest)),
        'backtest_std': float(np.std(random_backtest)),
    }

    # ================================================================
    # 2. DQN
    # ================================================================
    print("\n" + "="*70)
    print("PHASE 2: DQN WITH PRIORITY REPLAY")
    print("="*70)

    train_env2 = BoilerComplaintEnv(CSV_PATH, train_end_date="2024-12-31", mode="train")
    dqn_agent = DQNAgent(
        state_dim=8, n_actions=5, hidden_dim=128,
        lr=5e-4, gamma=0.99, tau=0.005,
        epsilon_start=1.0, epsilon_end=0.05, epsilon_decay=0.997,
        buffer_size=50000, batch_size=64,
        use_priority=True,
    )
    dqn_agent.train(train_env2, n_episodes=150, update_every=4)
    dqn_agent.plot_training(save_path="dqn_training_curves.png")

    # Evaluate
    dqn_eval_rewards, dqn_eval_actions = dqn_agent.evaluate(train_env2, n_episodes=30)

    # Backtest
    test_env2 = BoilerComplaintEnv(CSV_PATH, train_end_date="2024-12-31", mode="test")
    dqn_backtest_rewards, dqn_backtest_actions = dqn_agent.evaluate(test_env2, n_episodes=30)

    dqn_agent.save("dqn_model.pt")

    results['dqn'] = {
        'train_rewards': [float(r) for r in dqn_agent.episode_rewards],
        'eval_mean': float(np.mean(dqn_eval_rewards)),
        'eval_std': float(np.std(dqn_eval_rewards)),
        'eval_actions': {BoilerComplaintEnv.ACTION_NAMES[k]: v for k, v in dqn_eval_actions.items()},
        'backtest_mean': float(np.mean(dqn_backtest_rewards)),
        'backtest_std': float(np.std(dqn_backtest_rewards)),
        'backtest_actions': {BoilerComplaintEnv.ACTION_NAMES[k]: v for k, v in dqn_backtest_actions.items()},
    }

    # ================================================================
    # 3. COMPARISON PLOTS
    # ================================================================
    print("\n" + "="*70)
    print("GENERATING COMPARISON PLOTS")
    print("="*70)

    # --- Training curves comparison ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Reward curves
    td_rewards = results['td']['train_rewards']
    dqn_rewards = results['dqn']['train_rewards']
    w = 20

    td_smooth = np.convolve(td_rewards, np.ones(w)/w, mode='valid')
    dqn_smooth = np.convolve(dqn_rewards, np.ones(w)/w, mode='valid')

    axes[0].plot(range(w-1, len(td_rewards)), td_smooth, label='TD Q-Learning', color='steelblue', linewidth=2)
    axes[0].plot(range(w-1, len(dqn_rewards)), dqn_smooth, label='DQN (Priority Replay)', color='red', linewidth=2)
    axes[0].axhline(results['random']['train_mean'], color='gray', linestyle='--', label='Random Baseline')
    axes[0].set_title('Training Reward (20-episode smoothed)', fontweight='bold')
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Total Reward')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Evaluation bar chart
    methods = ['Random', 'TD Q-Learn', 'DQN']
    eval_means = [results['random']['train_mean'], results['td']['eval_mean'], results['dqn']['eval_mean']]
    eval_stds = [results['random']['train_std'], results['td']['eval_std'], results['dqn']['eval_std']]
    colors = ['gray', 'steelblue', 'red']

    bars = axes[1].bar(methods, eval_means, yerr=eval_stds, color=colors, alpha=0.8, capsize=5)
    axes[1].set_title('Evaluation Reward (Train Data)', fontweight='bold')
    axes[1].set_ylabel('Average Episode Reward')
    for bar, val in zip(bars, eval_means):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
                     f'{val:.0f}', ha='center', va='bottom', fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig("comparison_training.png", dpi=150, bbox_inches='tight')
    print("Saved comparison_training.png")

    # --- Backtest comparison ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    backtest_means = [results['random']['backtest_mean'], results['td']['backtest_mean'], results['dqn']['backtest_mean']]
    backtest_stds = [results['random']['backtest_std'], results['td']['backtest_std'], results['dqn']['backtest_std']]

    bars = axes[0].bar(methods, backtest_means, yerr=backtest_stds, color=colors, alpha=0.8, capsize=5)
    axes[0].set_title('Backtest Reward (2025+ Data)', fontweight='bold')
    axes[0].set_ylabel('Average Episode Reward')
    for bar, val in zip(bars, backtest_means):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
                     f'{val:.0f}', ha='center', va='bottom', fontweight='bold')
    axes[0].grid(True, alpha=0.3, axis='y')

    # Action distribution comparison
    x = np.arange(5)
    width = 0.25
    action_names_short = ['Dispatch', 'Schedule', 'Refer', 'Close', 'Pre-empt']

    td_act = results['td']['backtest_actions']
    dqn_act = results['dqn']['backtest_actions']
    td_total = sum(td_act.values())
    dqn_total = sum(dqn_act.values())

    td_pcts = [td_act.get(BoilerComplaintEnv.ACTION_NAMES[i], 0)/td_total*100 for i in range(5)]
    dqn_pcts = [dqn_act.get(BoilerComplaintEnv.ACTION_NAMES[i], 0)/dqn_total*100 for i in range(5)]

    axes[1].bar(x - width/2, td_pcts, width, label='TD Q-Learning', color='steelblue', alpha=0.8)
    axes[1].bar(x + width/2, dqn_pcts, width, label='DQN', color='red', alpha=0.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(action_names_short, rotation=15)
    axes[1].set_title('Action Distribution (Backtest)', fontweight='bold')
    axes[1].set_ylabel('% of Actions')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig("comparison_backtest.png", dpi=150, bbox_inches='tight')
    print("Saved comparison_backtest.png")

    # ================================================================
    # 4. SUMMARY
    # ================================================================
    print("\n" + "="*70)
    print("FINAL RESULTS SUMMARY")
    print("="*70)
    print(f"\n{'Method':<25} {'Train Eval':>15} {'Backtest':>15}")
    print("-"*55)
    print(f"{'Random':<25} {results['random']['train_mean']:>12.1f} ± {results['random']['train_std']:.0f} {results['random']['backtest_mean']:>10.1f} ± {results['random']['backtest_std']:.0f}")
    print(f"{'TD Q-Learning':<25} {results['td']['eval_mean']:>12.1f} ± {results['td']['eval_std']:.0f} {results['td']['backtest_mean']:>10.1f} ± {results['td']['backtest_std']:.0f}")
    print(f"{'DQN (Priority Replay)':<25} {results['dqn']['eval_mean']:>12.1f} ± {results['dqn']['eval_std']:.0f} {results['dqn']['backtest_mean']:>10.1f} ± {results['dqn']['backtest_std']:.0f}")

    td_improve = (results['td']['backtest_mean'] - results['random']['backtest_mean']) / abs(results['random']['backtest_mean']) * 100
    dqn_improve = (results['dqn']['backtest_mean'] - results['random']['backtest_mean']) / abs(results['random']['backtest_mean']) * 100
    print(f"\nTD improvement over random (backtest): {td_improve:+.1f}%")
    print(f"DQN improvement over random (backtest): {dqn_improve:+.1f}%")

    # Save results
    # Convert numpy types for JSON
    def to_serializable(obj):
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return obj

    serializable_results = {}
    for k, v in results.items():
        serializable_results[k] = {}
        for k2, v2 in v.items():
            if isinstance(v2, list):
                serializable_results[k][k2] = [to_serializable(x) for x in v2]
            elif isinstance(v2, dict):
                serializable_results[k][k2] = {str(k3): to_serializable(v3) for k3, v3 in v2.items()}
            else:
                serializable_results[k][k2] = to_serializable(v2)

    with open("results.json", "w") as f:
        json.dump(serializable_results, f, indent=2)
    print("\nSaved results.json")

    return results


if __name__ == "__main__":
    results = run_experiment()
