"""
REINFORCE with learned baseline for the NYC 311 boiler complaint task.
"""

from __future__ import annotations

from collections import defaultdict
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from boiler_env import BoilerComplaintEnv


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


class PolicyNetwork(nn.Module):
    """Two-layer policy network producing action probabilities."""

    def __init__(self, state_dim=8, n_actions=5, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, x):
        logits = self.net(x)
        return torch.softmax(logits, dim=-1)


class BaselineNetwork(nn.Module):
    """Two-layer value baseline network."""

    def __init__(self, state_dim=8, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class REINFORCEAgent:
    """Vanilla policy gradient with a learned state-value baseline."""

    def __init__(
        self,
        state_dim=8,
        n_actions=5,
        hidden_dim=128,
        gamma=0.99,
        lr_policy=1e-3,
        lr_baseline=5e-4,
        entropy_coef=0.01,
    ):
        self.state_dim = state_dim
        self.n_actions = n_actions
        self.hidden_dim = hidden_dim
        self.gamma = gamma
        self.entropy_coef = entropy_coef

        self.policy_net = PolicyNetwork(state_dim, n_actions, hidden_dim).to(device)
        self.baseline_net = BaselineNetwork(state_dim, hidden_dim).to(device)

        self.policy_optimizer = optim.Adam(self.policy_net.parameters(), lr=lr_policy)
        self.baseline_optimizer = optim.Adam(self.baseline_net.parameters(), lr=lr_baseline)
        self.value_loss_fn = nn.MSELoss()

        self.episode_rewards = []
        self.episode_lengths = []
        self.policy_losses = []
        self.baseline_losses = []
        self.entropy_history = []

    def _state_tensor(self, state):
        return torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)

    def select_action(self, state, training=True):
        state_t = self._state_tensor(state)
        probs = self.policy_net(state_t).squeeze(0)

        if training:
            dist = Categorical(probs=probs)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            entropy = dist.entropy()
            value = self.baseline_net(state_t).squeeze(0)
            return action.item(), log_prob, entropy, value

        action = torch.argmax(probs).item()
        return action

    def _compute_returns(self, rewards):
        returns = []
        running_return = 0.0
        for reward in reversed(rewards):
            running_return = reward + self.gamma * running_return
            returns.append(running_return)
        returns.reverse()
        return torch.as_tensor(returns, dtype=torch.float32, device=device)

    def train(self, env, n_episodes=200, verbose=True):
        """Train with full-episode Monte Carlo updates."""
        print(f"\n{'=' * 60}")
        print("REINFORCE TRAINING")
        print(f"{'=' * 60}")
        print(f"Episodes: {n_episodes}")
        print(
            f"gamma={self.gamma}, lr_policy={self.policy_optimizer.param_groups[0]['lr']}, "
            f"lr_baseline={self.baseline_optimizer.param_groups[0]['lr']}, "
            f"entropy={self.entropy_coef}"
        )
        print(f"Network: {sum(p.numel() for p in self.policy_net.parameters()):,} actor params")
        print(f"{'=' * 60}\n")

        start_time = time.time()

        for episode in range(n_episodes):
            obs, _ = env.reset()
            done = False

            states = []
            rewards = []
            log_probs = []
            entropies = []
            values = []

            episode_reward = 0.0
            steps = 0

            while not done:
                action, log_prob, entropy, value = self.select_action(obs, training=True)
                next_obs, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated

                states.append(obs)
                rewards.append(float(reward))
                log_probs.append(log_prob)
                entropies.append(entropy)
                values.append(value)

                obs = next_obs
                episode_reward += reward
                steps += 1

            returns = self._compute_returns(rewards)
            log_probs_t = torch.stack(log_probs)
            entropies_t = torch.stack(entropies)
            values_t = torch.stack(values).view(-1)

            advantages = returns - values_t.detach()
            policy_loss = -(advantages * log_probs_t).mean() - self.entropy_coef * entropies_t.mean()

            states_t = torch.as_tensor(np.asarray(states), dtype=torch.float32, device=device)
            baseline_values = self.baseline_net(states_t)
            baseline_loss = self.value_loss_fn(baseline_values, returns)

            self.policy_optimizer.zero_grad()
            policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 10.0)
            self.policy_optimizer.step()

            self.baseline_optimizer.zero_grad()
            baseline_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.baseline_net.parameters(), 10.0)
            self.baseline_optimizer.step()

            self.episode_rewards.append(float(episode_reward))
            self.episode_lengths.append(int(steps))
            self.policy_losses.append(float(policy_loss.item()))
            self.baseline_losses.append(float(baseline_loss.item()))
            self.entropy_history.append(float(entropies_t.mean().item()))

            if verbose and (episode + 1) % 20 == 0:
                recent_avg = np.mean(self.episode_rewards[-20:])
                recent_policy = np.mean(self.policy_losses[-20:])
                recent_value = np.mean(self.baseline_losses[-20:])
                print(
                    f"Episode {episode + 1:4d} | Reward: {episode_reward:8.1f} | "
                    f"Avg(20): {recent_avg:8.1f} | Policy: {recent_policy:8.4f} | "
                    f"Value: {recent_value:8.4f}"
                )

        elapsed = time.time() - start_time
        print(f"\nTraining complete in {elapsed:.1f}s")
        print(f"Final avg reward (last 20): {np.mean(self.episode_rewards[-20:]):.1f}")
        return self.episode_rewards

    def evaluate(self, env, n_episodes=20):
        """Evaluate the learned policy greedily."""
        print(f"\n{'=' * 60}")
        print("REINFORCE EVALUATION (greedy policy)")
        print(f"{'=' * 60}\n")

        rewards = []
        action_counts = defaultdict(int)
        episode_metrics = []

        for _ in range(n_episodes):
            obs, _ = env.reset()
            done = False
            episode_reward = 0.0

            while not done:
                action = self.select_action(obs, training=False)
                action_counts[action] += 1
                obs, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                episode_reward += reward

            rewards.append(float(episode_reward))
            if hasattr(env, "get_episode_metrics"):
                episode_metrics.append(env.get_episode_metrics())

        print(f"Eval reward: {np.mean(rewards):.1f} ± {np.std(rewards):.1f}")
        print("\nAction distribution:")
        total_actions = max(1, sum(action_counts.values()))
        for a in range(self.n_actions):
            count = action_counts[a]
            pct = count / total_actions * 100
            print(f"  {BoilerComplaintEnv.ACTION_NAMES[a]:30s}: {count:6d} ({pct:5.1f}%)")

        return rewards, action_counts, episode_metrics

    def plot_training(self, save_path=None):
        """Plot training curves."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        rewards = self.episode_rewards
        window = min(20, max(1, len(rewards) // 5))
        if window > 1:
            smoothed = np.convolve(rewards, np.ones(window) / window, mode="valid")
            axes[0, 0].plot(rewards, alpha=0.3, color="steelblue", label="Raw")
            axes[0, 0].plot(
                range(window - 1, len(rewards)),
                smoothed,
                color="red",
                linewidth=2,
                label=f"Smoothed ({window}-ep)",
            )
        else:
            axes[0, 0].plot(rewards, color="steelblue")
        axes[0, 0].set_title("Episode Reward", fontweight="bold")
        axes[0, 0].set_xlabel("Episode")
        axes[0, 0].set_ylabel("Total Reward")
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        axes[0, 1].plot(self.policy_losses, color="orange", alpha=0.6)
        axes[0, 1].set_title("Policy Loss", fontweight="bold")
        axes[0, 1].set_xlabel("Episode")
        axes[0, 1].set_ylabel("Loss")
        axes[0, 1].grid(True, alpha=0.3)

        axes[1, 0].plot(self.baseline_losses, color="green", alpha=0.6)
        axes[1, 0].set_title("Baseline Loss", fontweight="bold")
        axes[1, 0].set_xlabel("Episode")
        axes[1, 0].set_ylabel("MSE")
        axes[1, 0].grid(True, alpha=0.3)

        axes[1, 1].plot(self.entropy_history, color="purple", alpha=0.7, label="Entropy")
        axes[1, 1].set_title("Policy Entropy", fontweight="bold")
        axes[1, 1].set_xlabel("Episode")
        axes[1, 1].set_ylabel("Entropy")
        axes[1, 1].grid(True, alpha=0.3)

        plt.suptitle("REINFORCE Training Progress", fontsize=14, fontweight="bold")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Saved training plot to {save_path}")
        plt.show()

    def save(self, policy_path="reinforce_policy.pt", baseline_path="reinforce_baseline.pt"):
        torch.save(
            {
                "state_dim": self.state_dim,
                "n_actions": self.n_actions,
                "hidden_dim": self.hidden_dim,
                "policy_net": self.policy_net.state_dict(),
                "optimizer": self.policy_optimizer.state_dict(),
            },
            policy_path,
        )
        torch.save(
            {
                "state_dim": self.state_dim,
                "hidden_dim": self.hidden_dim,
                "baseline_net": self.baseline_net.state_dict(),
                "optimizer": self.baseline_optimizer.state_dict(),
            },
            baseline_path,
        )
        print(f"Saved REINFORCE policy to {policy_path}")
        print(f"Saved REINFORCE baseline to {baseline_path}")

    def load(self, policy_path="reinforce_policy.pt", baseline_path="reinforce_baseline.pt"):
        policy_ckpt = torch.load(policy_path, map_location=device)
        baseline_ckpt = torch.load(baseline_path, map_location=device)
        self.policy_net.load_state_dict(policy_ckpt["policy_net"])
        self.baseline_net.load_state_dict(baseline_ckpt["baseline_net"])
        self.policy_optimizer.load_state_dict(policy_ckpt["optimizer"])
        self.baseline_optimizer.load_state_dict(baseline_ckpt["optimizer"])
        print(f"Loaded REINFORCE policy from {policy_path}")
        print(f"Loaded REINFORCE baseline from {baseline_path}")
