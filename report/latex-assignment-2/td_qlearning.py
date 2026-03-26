"""
Tabular Q-Learning (TD) for NYC 311 Boiler Complaints
ORIE 5570 — Assignment 2

Implements epsilon-greedy Q-learning on the discretized state space.
Trains on 2020-2024 data, evaluates on 2025+ data.
"""

import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import pickle
import time
from pathlib import Path
from boiler_env import BoilerComplaintEnv


class TabularQLearning:
    """
    Q-Learning with epsilon-greedy exploration on discretized states.

    Q(s,a) ← Q(s,a) + α [R + γ max_a' Q(s',a') - Q(s,a)]
    """

    def __init__(self, n_actions=5, alpha=0.1, gamma=0.99,
                 epsilon_start=1.0, epsilon_end=0.05, epsilon_decay=0.995,
                 lambda_=0.7):
        self.n_actions = n_actions
        self.alpha = alpha          # learning rate
        self.gamma = gamma          # discount factor
        self.lambda_ = lambda_      # eligibility trace decay
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        # Q-table: defaultdict so new states auto-initialize to zeros
        self.q_table = defaultdict(lambda: np.zeros(n_actions))
        self.eligibility = defaultdict(lambda: np.zeros(n_actions))

        # Tracking
        self.episode_rewards = []
        self.episode_lengths = []
        self.q_table_sizes = []
        self.epsilon_history = []

    def select_action(self, state, training=True):
        """Epsilon-greedy action selection."""
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        else:
            q_values = self.q_table[state]
            # Break ties randomly
            max_q = np.max(q_values)
            best_actions = np.where(q_values == max_q)[0]
            return np.random.choice(best_actions)

    def update(self, state, action, reward, next_state, done):
        """Q(λ) update with eligibility traces."""
        current_q = self.q_table[state][action]

        if done:
            target = reward
        else:
            target = reward + self.gamma * np.max(self.q_table[next_state])

        td_error = target - current_q
        self.eligibility[state][action] += 1.0

        # Apply the TD error to all active traces, then decay traces.
        for s in list(self.eligibility.keys()):
            self.q_table[s] += self.alpha * td_error * self.eligibility[s]
            self.eligibility[s] *= self.gamma * self.lambda_
            if np.max(np.abs(self.eligibility[s])) < 1e-5:
                del self.eligibility[s]

    def decay_epsilon(self):
        """Decay exploration rate."""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

    def train(self, env, n_episodes=200, verbose=True):
        """Train the agent for n_episodes."""
        print(f"\n{'='*60}")
        print(f"TABULAR Q-LEARNING TRAINING")
        print(f"{'='*60}")
        print(f"Episodes: {n_episodes}")
        print(f"α={self.alpha}, γ={self.gamma}, λ={self.lambda_}, ε={self.epsilon}→{self.epsilon_end}")
        print(f"{'='*60}\n")

        start_time = time.time()

        for episode in range(n_episodes):
            obs, _ = env.reset()
            state = env.get_discretized_state(obs)
            self.eligibility.clear()

            episode_reward = 0
            steps = 0

            done = False
            while not done:
                action = self.select_action(state, training=True)
                next_obs, reward, terminated, truncated, info = env.step(action)
                next_state = env.get_discretized_state(next_obs)
                done = terminated or truncated

                self.update(state, action, reward, next_state, done)

                state = next_state
                episode_reward += reward
                steps += 1

            self.episode_rewards.append(episode_reward)
            self.episode_lengths.append(steps)
            self.q_table_sizes.append(len(self.q_table))
            self.epsilon_history.append(self.epsilon)

            self.decay_epsilon()

            if verbose and (episode + 1) % 20 == 0:
                recent_avg = np.mean(self.episode_rewards[-20:])
                print(f"Episode {episode+1:4d} | "
                      f"Reward: {episode_reward:8.1f} | "
                      f"Avg(20): {recent_avg:8.1f} | "
                      f"ε: {self.epsilon:.3f} | "
                      f"States: {len(self.q_table):,} | "
                      f"Steps: {steps}")

        elapsed = time.time() - start_time
        print(f"\nTraining complete in {elapsed:.1f}s")
        print(f"Final Q-table size: {len(self.q_table):,} states")
        print(f"Final avg reward (last 20): {np.mean(self.episode_rewards[-20:]):.1f}")

        return self.episode_rewards

    def evaluate(self, env, n_episodes=20):
        """Evaluate the learned policy (no exploration)."""
        print(f"\n{'='*60}")
        print(f"EVALUATION (greedy policy, no exploration)")
        print(f"{'='*60}\n")

        rewards = []
        action_counts = defaultdict(int)
        all_info = []

        for episode in range(n_episodes):
            obs, _ = env.reset()
            state = env.get_discretized_state(obs)

            episode_reward = 0
            done = False

            while not done:
                action = self.select_action(state, training=False)
                action_counts[action] += 1

                obs, reward, terminated, truncated, info = env.step(action)
                state = env.get_discretized_state(obs)
                done = terminated or truncated
                episode_reward += reward

            rewards.append(episode_reward)
            all_info.append(info)

        print(f"Eval reward: {np.mean(rewards):.1f} ± {np.std(rewards):.1f}")
        print(f"\nAction distribution:")
        total_actions = sum(action_counts.values())
        for a in range(self.n_actions):
            count = action_counts[a]
            pct = count / total_actions * 100
            print(f"  {BoilerComplaintEnv.ACTION_NAMES[a]:30s}: {count:6d} ({pct:5.1f}%)")

        return rewards, action_counts

    def get_policy_summary(self):
        """Analyze the learned Q-table to extract policy insights."""
        policy = {}
        for state, q_values in self.q_table.items():
            best_action = np.argmax(q_values)
            policy[state] = best_action

        # Count action preferences by season
        season_actions = defaultdict(lambda: defaultdict(int))
        season_names = {0: "Deep Winter", 1: "Shoulder", 2: "Mild", 3: "Summer"}

        for state, action in policy.items():
            season = state[4]  # season index in discretized state
            season_actions[season][action] += 1

        print(f"\n{'='*60}")
        print(f"LEARNED POLICY SUMMARY")
        print(f"{'='*60}")

        for season_idx, action_counts in sorted(season_actions.items()):
            print(f"\n{season_names.get(season_idx, f'Season {season_idx}')}:")
            total = sum(action_counts.values())
            for a in range(self.n_actions):
                count = action_counts[a]
                pct = count / total * 100 if total > 0 else 0
                bar = '█' * int(pct / 2)
                print(f"  {BoilerComplaintEnv.ACTION_NAMES[a]:30s}: {pct:5.1f}% {bar}")

        return policy

    def plot_training(self, save_path=None):
        """Plot training curves."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Reward curve with smoothing
        rewards = self.episode_rewards
        window = min(20, max(1, len(rewards) // 5))
        if window > 1:
            smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
            x = range(window - 1, len(rewards))
        else:
            smoothed = rewards
            x = range(len(rewards))

        axes[0, 0].plot(rewards, alpha=0.3, color='steelblue', label='Raw')
        axes[0, 0].plot(x, smoothed, color='red',
                        linewidth=2, label=f'Smoothed ({window}-ep)')
        axes[0, 0].set_title('Episode Reward', fontweight='bold')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Total Reward')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # Epsilon decay
        axes[0, 1].plot(self.epsilon_history, color='green', linewidth=2)
        axes[0, 1].set_title('Exploration Rate (ε)', fontweight='bold')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Epsilon')
        axes[0, 1].grid(True, alpha=0.3)

        # Q-table growth
        axes[1, 0].plot(self.q_table_sizes, color='purple', linewidth=2)
        axes[1, 0].set_title('Q-Table Size (Unique States Visited)', fontweight='bold')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Number of States')
        axes[1, 0].grid(True, alpha=0.3)

        # Episode lengths
        axes[1, 1].plot(self.episode_lengths, alpha=0.5, color='coral')
        axes[1, 1].set_title('Episode Length', fontweight='bold')
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Steps')
        axes[1, 1].grid(True, alpha=0.3)

        plt.suptitle('Tabular Q-Learning Training Progress', fontsize=14, fontweight='bold')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved training plot to {save_path}")
        plt.show()

    def save(self, path="q_table.pkl"):
        """Save Q-table to disk."""
        with open(path, 'wb') as f:
            pickle.dump(dict(self.q_table), f)
        print(f"Saved Q-table ({len(self.q_table)} states) to {path}")

    def load(self, path="q_table.pkl"):
        """Load Q-table from disk."""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.q_table = defaultdict(lambda: np.zeros(self.n_actions), data)
        print(f"Loaded Q-table ({len(self.q_table)} states) from {path}")


# ====================================================================
# Baseline comparison: Random agent
# ====================================================================
def evaluate_random_agent(env, n_episodes=20):
    """Random baseline for comparison."""
    rewards = []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        episode_reward = 0
        done = False
        while not done:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            episode_reward += reward
        rewards.append(episode_reward)
    return rewards


# ====================================================================
# Main
# ====================================================================
if __name__ == "__main__":
    csv_name = "311_Service_Requests_from_2020_to_Present_20260303.csv"
    CSV_PATH = Path(csv_name)
    if not CSV_PATH.exists():
        CSV_PATH = Path(__file__).resolve().parents[1] / "data" / csv_name

    # --- Train ---
    train_env = BoilerComplaintEnv(str(CSV_PATH), train_end_date="2024-12-31", mode="train")
    agent = TabularQLearning(
        n_actions=5,
        alpha=0.08,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.995,
        lambda_=0.7
    )
    agent.train(train_env, n_episodes=220)
    agent.plot_training(save_path="td_training_curves.png")
    agent.get_policy_summary()

    # --- Evaluate on training env ---
    print("\n\n--- EVALUATION ON TRAINING DATA ---")
    eval_rewards, eval_actions = agent.evaluate(train_env, n_episodes=20)

    # --- Random baseline ---
    print("\n\n--- RANDOM BASELINE ---")
    random_rewards = evaluate_random_agent(train_env, n_episodes=20)
    print(f"Random agent reward: {np.mean(random_rewards):.1f} ± {np.std(random_rewards):.1f}")

    # --- Comparison ---
    print(f"\n{'='*60}")
    print(f"COMPARISON")
    print(f"{'='*60}")
    print(f"Q-Learning avg reward: {np.mean(eval_rewards):8.1f}")
    print(f"Random avg reward:     {np.mean(random_rewards):8.1f}")
    improvement = ((np.mean(eval_rewards) - np.mean(random_rewards))
                   / abs(np.mean(random_rewards)) * 100)
    print(f"Improvement:           {improvement:+.1f}%")

    # --- Backtest on 2025+ data ---
    print("\n\n--- BACKTEST ON 2025+ DATA ---")
    test_env = BoilerComplaintEnv(str(CSV_PATH), train_end_date="2024-12-31", mode="test")
    backtest_rewards, backtest_actions = agent.evaluate(test_env, n_episodes=20)
    random_backtest = evaluate_random_agent(test_env, n_episodes=20)
    print(f"\nBacktest Q-Learning: {np.mean(backtest_rewards):.1f} ± {np.std(backtest_rewards):.1f}")
    print(f"Backtest Random:     {np.mean(random_backtest):.1f} ± {np.std(random_backtest):.1f}")

    # Save
    agent.save("q_table.pkl")
    print("\nDone!")
