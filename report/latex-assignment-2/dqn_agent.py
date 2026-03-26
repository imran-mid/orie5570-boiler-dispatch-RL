"""
Deep Q-Network (DQN) for NYC 311 Boiler Complaints
ORIE 5570 — Assignment 2

Implements DQN with:
- Experience Replay buffer
- Target Network (periodic updates)
- Priority Replay (proportional prioritization)
- Epsilon-greedy exploration

Uses the raw continuous state vector (no discretization needed).
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque, namedtuple, defaultdict
import random
import time
from boiler_env import BoilerComplaintEnv

# Use GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

Transition = namedtuple('Transition', ('state', 'action', 'reward', 'next_state', 'done'))


# ====================================================================
# Neural Network
# ====================================================================
class QNetwork(nn.Module):
    """
    Q-value estimator: takes state vector → outputs Q-value for each action.
    Architecture: 3-layer MLP with ReLU activations.
    """

    def __init__(self, state_dim=8, n_actions=5, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, n_actions)
        )

    def forward(self, x):
        return self.net(x)


# ====================================================================
# Replay Buffers
# ====================================================================
class ReplayBuffer:
    """Standard experience replay buffer."""

    def __init__(self, capacity=50000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append(Transition(state, action, reward, next_state, done))

    def sample(self, batch_size):
        transitions = random.sample(self.buffer, batch_size)
        batch = Transition(*zip(*transitions))
        return batch

    def __len__(self):
        return len(self.buffer)


class PrioritizedReplayBuffer:
    """
    Prioritized Experience Replay.
    Transitions with higher TD error are sampled more frequently.
    This helps the agent learn more from surprising/important experiences
    (e.g., winter stress periods, as suggested in the slides).
    """

    def __init__(self, capacity=50000, alpha=0.6, beta_start=0.4, beta_frames=100000):
        self.capacity = capacity
        self.alpha = alpha          # prioritization exponent
        self.beta_start = beta_start
        self.beta_frames = beta_frames
        self.frame = 0

        self.buffer = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.max_priority = 1.0

    @property
    def beta(self):
        """Anneal beta from beta_start to 1.0."""
        return min(1.0, self.beta_start + self.frame * (1.0 - self.beta_start) / self.beta_frames)

    def push(self, state, action, reward, next_state, done):
        transition = Transition(state, action, reward, next_state, done)
        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
        else:
            self.buffer[self.pos] = transition
        self.priorities[self.pos] = self.max_priority
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size):
        self.frame += 1
        n = len(self.buffer)
        priorities = self.priorities[:n] ** self.alpha
        probs = priorities / priorities.sum()

        indices = np.random.choice(n, batch_size, p=probs, replace=False)
        transitions = [self.buffer[i] for i in indices]
        batch = Transition(*zip(*transitions))

        # Importance sampling weights
        weights = (n * probs[indices]) ** (-self.beta)
        weights /= weights.max()

        return batch, indices, torch.FloatTensor(weights).to(device)

    def update_priorities(self, indices, td_errors):
        for idx, td_error in zip(indices, td_errors):
            self.priorities[idx] = abs(td_error) + 1e-6
            self.max_priority = max(self.max_priority, self.priorities[idx])

    def __len__(self):
        return len(self.buffer)


# ====================================================================
# DQN Agent
# ====================================================================
class DQNAgent:
    """
    DQN Agent with target network, experience replay, and optional priority replay.
    """

    def __init__(self, state_dim=8, n_actions=5, hidden_dim=128,
                 lr=1e-3, gamma=0.99, tau=0.005,
                 epsilon_start=1.0, epsilon_end=0.05, epsilon_decay=0.998,
                 buffer_size=50000, batch_size=64,
                 use_priority=True):

        self.state_dim = state_dim
        self.n_actions = n_actions
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.use_priority = use_priority

        # Networks
        self.q_net = QNetwork(state_dim, n_actions, hidden_dim).to(device)
        self.target_net = QNetwork(state_dim, n_actions, hidden_dim).to(device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss(reduction='none')  # Huber loss

        # Replay buffer
        if use_priority:
            self.buffer = PrioritizedReplayBuffer(capacity=buffer_size)
        else:
            self.buffer = ReplayBuffer(capacity=buffer_size)

        # Tracking
        self.episode_rewards = []
        self.episode_lengths = []
        self.losses = []
        self.epsilon_history = []
        self.total_steps = 0

    def select_action(self, state, training=True):
        if training and random.random() < self.epsilon:
            return random.randint(0, self.n_actions - 1)
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(device)
            q_values = self.q_net(state_t)
            return q_values.argmax(dim=1).item()

    def _soft_update(self):
        """Soft update target network: θ_target ← τ·θ_policy + (1-τ)·θ_target"""
        for target_param, policy_param in zip(self.target_net.parameters(), self.q_net.parameters()):
            target_param.data.copy_(self.tau * policy_param.data + (1.0 - self.tau) * target_param.data)

    def _train_step(self):
        """One gradient step on a batch from the replay buffer."""
        if len(self.buffer) < self.batch_size:
            return None

        if self.use_priority:
            batch, indices, weights = self.buffer.sample(self.batch_size)
        else:
            batch = self.buffer.sample(self.batch_size)
            weights = torch.ones(self.batch_size).to(device)
            indices = None

        states = torch.FloatTensor(np.array(batch.state)).to(device)
        actions = torch.LongTensor(batch.action).to(device)
        rewards = torch.FloatTensor(batch.reward).to(device)
        next_states = torch.FloatTensor(np.array(batch.next_state)).to(device)
        dones = torch.FloatTensor(batch.done).to(device)

        # Current Q-values
        current_q = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Target Q-values (from target network)
        with torch.no_grad():
            next_q = self.target_net(next_states).max(1)[0]
            target_q = rewards + self.gamma * next_q * (1 - dones)

        # Compute loss with importance sampling weights
        td_errors = current_q - target_q
        loss = (weights * self.loss_fn(current_q, target_q)).mean()

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), 10.0)
        self.optimizer.step()

        # Update priorities
        if self.use_priority and indices is not None:
            self.buffer.update_priorities(indices, td_errors.detach().cpu().numpy())

        self._soft_update()

        return loss.item()

    def train(self, env, n_episodes=200, update_every=4, verbose=True):
        """Train the DQN agent."""
        print(f"\n{'='*60}")
        print(f"DQN TRAINING {'(Priority Replay)' if self.use_priority else '(Standard Replay)'}")
        print(f"{'='*60}")
        print(f"Episodes: {n_episodes} | Batch: {self.batch_size} | LR: {self.optimizer.param_groups[0]['lr']}")
        print(f"γ={self.gamma}, τ={self.tau}, ε={self.epsilon}→{self.epsilon_end}")
        print(f"Network: {sum(p.numel() for p in self.q_net.parameters()):,} parameters")
        print(f"{'='*60}\n")

        start_time = time.time()

        for episode in range(n_episodes):
            obs, _ = env.reset()
            episode_reward = 0
            episode_loss = []
            steps = 0
            done = False

            while not done:
                action = self.select_action(obs, training=True)
                next_obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

                self.buffer.push(obs, action, reward, next_obs, float(done))
                self.total_steps += 1

                # Train every N steps
                if self.total_steps % update_every == 0:
                    loss = self._train_step()
                    if loss is not None:
                        episode_loss.append(loss)

                obs = next_obs
                episode_reward += reward
                steps += 1

            self.episode_rewards.append(episode_reward)
            self.episode_lengths.append(steps)
            self.epsilon_history.append(self.epsilon)
            if episode_loss:
                self.losses.append(np.mean(episode_loss))

            self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

            if verbose and (episode + 1) % 20 == 0:
                recent_avg = np.mean(self.episode_rewards[-20:])
                avg_loss = np.mean(self.losses[-20:]) if self.losses else 0
                print(f"Episode {episode+1:4d} | "
                      f"Reward: {episode_reward:8.1f} | "
                      f"Avg(20): {recent_avg:8.1f} | "
                      f"Loss: {avg_loss:.4f} | "
                      f"ε: {self.epsilon:.3f} | "
                      f"Buffer: {len(self.buffer):,}")

        elapsed = time.time() - start_time
        print(f"\nTraining complete in {elapsed:.1f}s ({self.total_steps:,} total steps)")
        print(f"Final avg reward (last 20): {np.mean(self.episode_rewards[-20:]):.1f}")

        return self.episode_rewards

    def evaluate(self, env, n_episodes=20):
        """Evaluate the learned policy (greedy, no exploration)."""
        print(f"\n{'='*60}")
        print(f"DQN EVALUATION (greedy policy)")
        print(f"{'='*60}\n")

        rewards = []
        action_counts = defaultdict(int)

        for episode in range(n_episodes):
            obs, _ = env.reset()
            episode_reward = 0
            done = False

            while not done:
                action = self.select_action(obs, training=False)
                action_counts[action] += 1
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                episode_reward += reward

            rewards.append(episode_reward)

        print(f"Eval reward: {np.mean(rewards):.1f} ± {np.std(rewards):.1f}")
        print(f"\nAction distribution:")
        total_actions = sum(action_counts.values())
        for a in range(self.n_actions):
            count = action_counts[a]
            pct = count / total_actions * 100
            print(f"  {BoilerComplaintEnv.ACTION_NAMES[a]:30s}: {count:6d} ({pct:5.1f}%)")

        return rewards, action_counts

    def plot_training(self, save_path=None):
        """Plot training curves."""
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Reward
        rewards = self.episode_rewards
        window = min(20, max(1, len(rewards) // 5))
        if window > 1:
            smoothed = np.convolve(rewards, np.ones(window)/window, mode='valid')
            axes[0, 0].plot(rewards, alpha=0.3, color='steelblue', label='Raw')
            axes[0, 0].plot(range(window-1, len(rewards)), smoothed, color='red', linewidth=2, label=f'Smoothed ({window}-ep)')
        else:
            axes[0, 0].plot(rewards, color='steelblue')
        axes[0, 0].set_title('Episode Reward', fontweight='bold')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Total Reward')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # Loss
        if self.losses:
            axes[0, 1].plot(self.losses, color='orange', alpha=0.5)
            if len(self.losses) > 10:
                sm = np.convolve(self.losses, np.ones(10)/10, mode='valid')
                axes[0, 1].plot(range(9, len(self.losses)), sm, color='red', linewidth=2)
        axes[0, 1].set_title('Training Loss (Huber)', fontweight='bold')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].grid(True, alpha=0.3)

        # Epsilon
        axes[1, 0].plot(self.epsilon_history, color='green', linewidth=2)
        axes[1, 0].set_title('Exploration Rate (ε)', fontweight='bold')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Epsilon')
        axes[1, 0].grid(True, alpha=0.3)

        # Episode lengths
        axes[1, 1].plot(self.episode_lengths, alpha=0.5, color='coral')
        axes[1, 1].set_title('Episode Length', fontweight='bold')
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Steps')
        axes[1, 1].grid(True, alpha=0.3)

        plt.suptitle('DQN Training Progress', fontsize=14, fontweight='bold')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved training plot to {save_path}")
        plt.show()

    def save(self, path="dqn_model.pt"):
        torch.save({
            'q_net': self.q_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
        }, path)
        print(f"Saved DQN model to {path}")

    def load(self, path="dqn_model.pt"):
        checkpoint = torch.load(path, map_location=device)
        self.q_net.load_state_dict(checkpoint['q_net'])
        self.target_net.load_state_dict(checkpoint['target_net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        print(f"Loaded DQN model from {path}")


# ====================================================================
# Main
# ====================================================================
if __name__ == "__main__":
    CSV_PATH = "311_Service_Requests_from_2020_to_Present_20260303.csv"

    # --- Train ---
    train_env = BoilerComplaintEnv(CSV_PATH, train_end_date="2024-12-31", mode="train")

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

    agent.train(train_env, n_episodes=200, update_every=4)
    agent.plot_training(save_path="dqn_training_curves.png")

    # --- Evaluate on train ---
    print("\n\n--- EVALUATION ON TRAINING DATA ---")
    eval_rewards, eval_actions = agent.evaluate(train_env, n_episodes=20)

    # --- Backtest on 2025+ ---
    print("\n\n--- BACKTEST ON 2025+ DATA ---")
    test_env = BoilerComplaintEnv(CSV_PATH, train_end_date="2024-12-31", mode="test")
    backtest_rewards, backtest_actions = agent.evaluate(test_env, n_episodes=20)

    # --- Save ---
    agent.save("dqn_model.pt")
    print("\nDone!")
