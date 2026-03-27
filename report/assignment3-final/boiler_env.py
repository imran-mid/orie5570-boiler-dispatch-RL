"""
NYC 311 Boiler Complaint RL Environment
ORIE 5570 — Assignment 2

Custom Gymnasium environment simulating a DOB manager responding to boiler complaints.
Each timestep = 1 hour. The agent observes complaint state and decides how to allocate resources.

State: (n_open, n_new_this_hour, n_recurrent, rolling_24h, month, hour, day_of_week, borough_idx)
Actions: 0=Dispatch Immediately, 1=Schedule Inspection, 2=Refer to Other Agency, 3=Close/No Action, 4=Pre-emptive Outreach
Reward: +R for resolutions, -penalty for open backlog, -cost for dispatching
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from collections import defaultdict
from pathlib import Path


class BoilerComplaintEnv(gym.Env):
    """
    Simulates hourly DOB decision-making for boiler complaints.

    Built from historical 311 data — arrival patterns, resolution outcomes,
    and geographic distributions are all data-driven.
    """

    metadata = {"render_modes": ["human"]}

    # Action definitions
    DISPATCH_IMMEDIATE = 0
    SCHEDULE_INSPECTION = 1
    REFER_OTHER_AGENCY = 2
    CLOSE_NO_ACTION = 3
    PREEMPTIVE_OUTREACH = 4

    ACTION_NAMES = {
        0: "Dispatch Immediately",
        1: "Schedule Inspection",
        2: "Refer to Other Agency",
        3: "Close / No Action",
        4: "Pre-emptive Outreach"
    }

    def __init__(
        self,
        csv_path,
        train_end_date="2024-12-31",
        mode="train",
        use_weather=False,
        weather_path=None,
        include_temp_forecast=False,
        small_state=False,
    ):
        super().__init__()

        self.mode = mode
        self.use_weather = use_weather
        self.include_temp_forecast = include_temp_forecast
        self.small_state = small_state
        self.weather_path = Path(weather_path).expanduser().resolve() if weather_path else None
        self._load_and_preprocess(csv_path, train_end_date)
        if self.use_weather:
            self._load_weather_data()
        self._build_arrival_model()
        self._build_resolution_model()

        # Action space: 5 discrete actions
        self.action_space = spaces.Discrete(5)

        # Observation space: base 8 features + optional weather features.
        # Base: [n_open, n_new, n_recurrent, rolling_24h, month, hour, dow, borough_idx]
        low = [0, 0, 0, 0, 1, 0, 0, 0]
        high = [500, 50, 100, 200, 12, 23, 6, 4]
        if self.use_weather:
            low.append(-30.0)   # current temp C
            high.append(45.0)
            if self.include_temp_forecast:
                low.extend([-30.0, -30.0])  # next24h mean, next48h mean
                high.extend([45.0, 45.0])

        self.observation_space = spaces.Box(
            low=np.array(low, dtype=np.float32),
            high=np.array(high, dtype=np.float32),
            dtype=np.float32,
        )

        # Environment parameters — TUNED v2
        # Key insight: resolution reward must dominate action cost so the agent
        # learns that investing in dispatch pays off through reduced backlog.
        self.dispatch_cost = 1.0        # cost per dispatch (reduced from 2.0)
        self.schedule_cost = 0.3        # lower cost, delayed response
        self.refer_cost = 0.2           # minimal cost
        self.preemptive_cost = 0.8      # moderate cost
        self.backlog_penalty_base = 0.3 # per open complaint per hour (log-scaled in step)
        self.winter_multiplier = 2.0    # penalty doubles in winter
        self.resolution_reward = 10.0   # reward for closing a complaint (increased from 5)
        self.recurrence_penalty = 2.0   # extra penalty if complaint recurs
        self.fast_resolution_bonus = 3.0 # bonus for resolving within 48h

        # Resolution probabilities per action [prob_resolve, avg_hours_to_resolve]
        # Derived from data analysis
        self.resolution_params = {
            0: {"prob": 0.70, "avg_hours": 48},    # dispatch: high success, fast
            1: {"prob": 0.55, "avg_hours": 120},    # schedule: moderate success, slower
            2: {"prob": 0.30, "avg_hours": 168},    # refer: low success, very slow
            3: {"prob": 0.10, "avg_hours": 0},      # close: rarely resolves, but no cost
            4: {"prob": 0.40, "avg_hours": 72},     # preemptive: moderate, prevents future
        }

        self.reset()

    def _load_and_preprocess(self, csv_path, train_end_date):
        """Load CSV and compute data-driven distributions."""
        df = pd.read_csv(csv_path)
        df['Created Date'] = pd.to_datetime(df['Created Date'])
        df['Closed Date'] = pd.to_datetime(df['Closed Date'])

        # Borough mapping
        self.borough_map = {b: i for i, b in enumerate(
            ['MANHATTAN', 'BROOKLYN', 'BRONX', 'QUEENS', 'STATEN ISLAND']
        )}
        df['borough_idx'] = df['Borough'].map(self.borough_map).fillna(0).astype(int)

        # Split train/test
        cutoff = pd.Timestamp(train_end_date)
        if self.mode == "train":
            self.df = df[df['Created Date'] <= cutoff].copy()
        else:
            self.df = df[df['Created Date'] > cutoff].copy()

        # Resolution time in hours
        self.df['resolution_hours'] = (
            self.df['Closed Date'] - self.df['Created Date']
        ).dt.total_seconds() / 3600

        # Recurrence: count complaints per address
        addr_counts = self.df.groupby('Incident Address').cumcount()
        self.df['is_recurrent'] = (addr_counts > 0).astype(int)

        # Time features
        self.df['hour'] = self.df['Created Date'].dt.hour
        self.df['month'] = self.df['Created Date'].dt.month
        self.df['dow'] = self.df['Created Date'].dt.dayofweek

        print(f"[BoilerEnv] Loaded {len(self.df)} complaints ({self.mode} set)")
        print(f"[BoilerEnv] Date range: {self.df['Created Date'].min()} → {self.df['Created Date'].max()}")

    def _load_weather_data(self):
        """Load hourly weather features aligned to local hourly timestamps."""
        if not self.weather_path or not self.weather_path.exists():
            raise FileNotFoundError(
                f"Weather enabled but weather file missing: {self.weather_path}"
            )

        weather = pd.read_csv(self.weather_path, parse_dates=["time"])
        weather["time"] = weather["time"].dt.floor("h")

        weather_cols = ["temperature_c"]
        if self.include_temp_forecast:
            weather_cols.extend(["temp_next_24h_mean_c", "temp_next_48h_mean_c"])

        missing = [c for c in weather_cols if c not in weather.columns]
        if missing:
            raise ValueError(
                f"Weather file missing required columns {missing}: {self.weather_path}"
            )

        self.weather_cols = weather_cols
        self.weather_lookup = weather.set_index("time")[weather_cols].to_dict("index")
        self.weather_global_mean = {
            c: float(weather[c].mean()) for c in weather_cols
        }
        self.weather_month_hour_mean = (
            weather.assign(month=weather["time"].dt.month, hour=weather["time"].dt.hour)
            .groupby(["month", "hour"])[weather_cols]
            .mean()
            .to_dict("index")
        )
        print(
            f"[BoilerEnv] Loaded weather rows: {len(weather):,} "
            f"from {weather['time'].min()} to {weather['time'].max()}"
        )

    def _build_arrival_model(self):
        """Build empirical arrival rate distributions from historical data."""
        # Hourly arrival counts by (month, hour, dow)
        self.df['date_hour'] = self.df['Created Date'].dt.floor('h')

        hourly = self.df.groupby('date_hour').agg(
            count=('Unique Key', 'size'),
            n_recurrent=('is_recurrent', 'sum'),
            borough_idx=('borough_idx', 'first')
        ).reset_index()

        hourly['month'] = hourly['date_hour'].dt.month
        hourly['hour'] = hourly['date_hour'].dt.hour
        hourly['dow'] = hourly['date_hour'].dt.dayofweek

        # Average arrivals by (month, hour)
        self.arrival_rates = hourly.groupby(['month', 'hour']).agg(
            mean_count=('count', 'mean'),
            std_count=('count', 'std'),
            mean_recurrent=('n_recurrent', 'mean')
        ).to_dict('index')

        # Borough distribution by month
        borough_monthly = self.df.groupby(['month', 'borough_idx']).size()
        borough_monthly = borough_monthly.unstack(fill_value=0)
        self.borough_probs = {}
        for m in range(1, 13):
            if m in borough_monthly.index:
                row = borough_monthly.loc[m]
                self.borough_probs[m] = (row / row.sum()).values
            else:
                self.borough_probs[m] = np.array([0.29, 0.28, 0.23, 0.18, 0.02])

    def _build_resolution_model(self):
        """Build resolution outcome distributions from data."""
        closed = self.df[self.df['Status'] == 'Closed'].copy()

        if len(closed) > 0:
            self.median_resolution_hours = closed['resolution_hours'].median()
            self.p90_resolution_hours = closed['resolution_hours'].quantile(0.9)
        else:
            self.median_resolution_hours = 72
            self.p90_resolution_hours = 336

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Start at beginning of data period
        if len(self.df) > 0:
            self.start_date = self.df['Created Date'].min().floor('h')
        else:
            self.start_date = pd.Timestamp("2020-01-01")

        self.current_step = 0
        self.current_time = self.start_date

        # State tracking
        self.n_open = 0
        self.n_recurrent = 0
        self.recent_arrivals = []  # last 168 hours (7 days)
        self.total_resolved = 0
        self.total_reward = 0
        self.pending_resolutions = []  # (resolve_at_step, count, expected_hours)

        # Episode length: ~6 months of hourly data = ~4380 steps
        self.max_steps = min(4380, len(self.df) * 24 // max(1, len(self.df) // 100))
        self.max_steps = max(self.max_steps, 2000)

        obs = self._get_obs()
        return obs, {}

    def _get_obs(self):
        """Construct observation vector."""
        month = self.current_time.month
        hour = self.current_time.hour
        dow = self.current_time.dayofweek

        # Rolling 24h volume
        rolling_24h = sum(self.recent_arrivals[-24:]) if self.recent_arrivals else 0

        # Sample borough for this timestep
        probs = self.borough_probs.get(month, np.array([0.29, 0.28, 0.23, 0.18, 0.02]))
        if len(probs) < 5:
            probs = np.array([0.29, 0.28, 0.23, 0.18, 0.02])
        borough_idx = self.np_random.choice(5, p=probs)

        n_new = self._sample_arrivals(month, hour)
        self.recent_arrivals.append(n_new)
        if len(self.recent_arrivals) > 168:
            self.recent_arrivals = self.recent_arrivals[-168:]

        self.n_open += n_new

        obs_values = [
            min(self.n_open, 500),
            min(n_new, 50),
            min(self.n_recurrent, 100),
            min(rolling_24h, 200),
            month,
            hour,
            dow,
            borough_idx
        ]

        if self.use_weather:
            weather_vals = self._get_weather_features(self.current_time.floor("h"), month, hour)
            obs_values.extend(weather_vals)

        obs = np.array(obs_values, dtype=np.float32)

        self._current_new = n_new
        return obs

    def _get_weather_features(self, ts_hour, month, hour):
        data = self.weather_lookup.get(ts_hour)
        if data is None:
            data = self.weather_month_hour_mean.get((month, hour), self.weather_global_mean)
        return [float(data[col]) for col in self.weather_cols]

    def _sample_arrivals(self, month, hour):
        """Sample number of new complaints from empirical distribution."""
        key = (month, hour)
        if key in self.arrival_rates:
            mean = self.arrival_rates[key]['mean_count']
            std = self.arrival_rates[key].get('std_count', mean * 0.5)
            if np.isnan(std) or std == 0:
                std = max(mean * 0.5, 0.5)
            n = max(0, int(self.np_random.normal(mean, std)))
        else:
            # Fallback: low arrival rate
            n = self.np_random.poisson(0.5)
        return n

    def step(self, action):
        """Execute one hourly timestep."""
        assert self.action_space.contains(action), f"Invalid action: {action}"

        reward = 0.0
        month = self.current_time.month
        is_winter = month in [11, 12, 1, 2, 3]

        # --- Action costs (only charged when there ARE complaints to process) ---
        n_to_charge = max(self._current_new, 0)
        if n_to_charge > 0:
            if action == self.DISPATCH_IMMEDIATE:
                reward -= self.dispatch_cost * n_to_charge
            elif action == self.SCHEDULE_INSPECTION:
                reward -= self.schedule_cost * n_to_charge
            elif action == self.REFER_OTHER_AGENCY:
                reward -= self.refer_cost * n_to_charge
            elif action == self.PREEMPTIVE_OUTREACH:
                reward -= self.preemptive_cost * n_to_charge
            # CLOSE_NO_ACTION: no cost

        # --- Resolution outcomes ---
        params = self.resolution_params[action]
        n_to_process = self._current_new

        if n_to_process > 0:
            # Each new complaint has a probability of being resolved
            n_resolved_now = self.np_random.binomial(n_to_process, params["prob"])

            if params["avg_hours"] > 0 and n_resolved_now > 0:
                # Delayed resolution — schedule it
                avg_h = params["avg_hours"]
                resolve_step = self.current_step + max(1, int(
                    self.np_random.exponential(avg_h)
                ))
                self.pending_resolutions.append((resolve_step, n_resolved_now, avg_h))
            elif n_resolved_now > 0:
                # Immediate close (action=3) — weak resolution
                self.n_open = max(0, self.n_open - n_resolved_now)
                self.total_resolved += n_resolved_now
                reward += n_resolved_now * self.resolution_reward * 0.2

        # --- Process pending resolutions ---
        still_pending = []
        for entry in self.pending_resolutions:
            resolve_at, count, expected_hours = entry
            if self.current_step >= resolve_at:
                self.n_open = max(0, self.n_open - count)
                self.total_resolved += count
                actual_hours = self.current_step - (resolve_at - expected_hours)
                reward += count * self.resolution_reward
                # Bonus for fast resolution
                if expected_hours <= 48:
                    reward += count * self.fast_resolution_bonus
            else:
                still_pending.append(entry)
        self.pending_resolutions = still_pending

        # --- Backlog penalty (scaled by log to prevent domination) ---
        if self.n_open > 0:
            backlog_pen = self.backlog_penalty_base * np.log1p(self.n_open)
            if is_winter:
                backlog_pen *= self.winter_multiplier
            reward -= backlog_pen

        # --- Recurrence penalty ---
        if action in [self.CLOSE_NO_ACTION, self.REFER_OTHER_AGENCY]:
            recurrence_chance = 0.15
        elif action == self.PREEMPTIVE_OUTREACH:
            recurrence_chance = 0.02
        else:
            recurrence_chance = 0.08

        new_recurrences = self.np_random.binomial(max(self._current_new, 0), recurrence_chance)
        self.n_recurrent += new_recurrences
        if new_recurrences > 0:
            reward -= new_recurrences * self.recurrence_penalty

        # --- Advance time ---
        self.current_step += 1
        self.current_time += pd.Timedelta(hours=1)
        self.total_reward += reward

        # --- Check termination ---
        terminated = self.current_step >= self.max_steps
        truncated = False

        obs = self._get_obs()

        info = {
            "step": self.current_step,
            "time": str(self.current_time),
            "n_open": self.n_open,
            "total_resolved": self.total_resolved,
            "total_reward": self.total_reward,
            "action_name": self.ACTION_NAMES[action],
        }

        return obs, reward, terminated, truncated, info

    @staticmethod
    def _bucketize(value, upper_bounds):
        """Return bin index for value using inclusive upper bounds."""
        for idx, bound in enumerate(upper_bounds):
            if value <= bound:
                return idx
        return len(upper_bounds)

    def get_discretized_state(self, obs, small_state=False):
        """
        Discretize continuous observation for tabular TD learning.
        Returns a hashable tuple suitable as a dictionary key.

        Refined bins preserve backlog gradients that were previously lost
        with very coarse bucketing.
        - hour: binned to [night, morning, afternoon, evening]
        - dow: weekday(0) vs weekend(1)
        - borough: as-is (0-4)
        """
        n_open = obs[0]
        n_new = obs[1]
        n_recurrent = obs[2]
        rolling_24h = obs[3]
        month = int(obs[4])
        hour = int(obs[5])
        dow = int(obs[6])
        borough = int(obs[7])

        if small_state or self.small_state:
            # Coarser state space for faster, denser TD coverage.
            open_bin = int(np.digitize(n_open, [15, 40]))       # 0-14, 15-39, 40+
            new_bin = int(np.digitize(n_new, [3, 8]))           # 0-2, 3-7, 8+
            rec_bin = int(np.digitize(n_recurrent, [1, 4]))     # 0, 1-3, 4+

            # Season mapping unchanged.
            if month in [12, 1, 2]:
                season = 0
            elif month in [3, 11]:
                season = 1
            elif month in [4, 5, 10]:
                season = 2
            else:
                season = 3

            hour_bin = hour // 6   # 0-5, 6-11, 12-17, 18-23
            is_weekend = 1 if dow >= 5 else 0
            return (open_bin, new_bin, rec_bin, season, hour_bin, is_weekend)

        # Finer buckets for TD to better distinguish "moderate" vs "severe" backlog.
        open_bin = self._bucketize(
            n_open, [2, 5, 8, 12, 18, 26, 38, 55, 80, 120, 180, 260]
        )
        new_bin = self._bucketize(n_new, [0, 1, 2, 3, 4, 6, 8, 11, 15, 20])
        rec_bin = self._bucketize(n_recurrent, [0, 1, 2, 3, 5, 7, 10, 14, 20, 30])
        roll_bin = self._bucketize(
            rolling_24h, [2, 5, 9, 14, 20, 28, 38, 52, 70, 95, 130, 170]
        )

        # Season from month
        if month in [12, 1, 2]:
            season = 0  # deep winter
        elif month in [3, 11]:
            season = 1  # shoulder winter
        elif month in [4, 5, 10]:
            season = 2  # mild
        else:
            season = 3  # summer

        # Hour bin
        if hour < 6:
            hour_bin = 0  # night
        elif hour < 12:
            hour_bin = 1  # morning
        elif hour < 18:
            hour_bin = 2  # afternoon
        else:
            hour_bin = 3  # evening

        # Weekend flag
        is_weekend = 1 if dow >= 5 else 0

        state = [open_bin, new_bin, rec_bin, roll_bin, season, hour_bin, is_weekend, borough]

        # Optional weather bins.
        if len(obs) >= 9:
            temp_now = obs[8]
            temp_now_bin = self._bucketize(temp_now, [-10, -5, 0, 5, 10, 15, 20, 25, 30])
            state.append(temp_now_bin)
        if len(obs) >= 10:
            temp_next24 = obs[9]
            temp_next24_bin = self._bucketize(temp_next24, [-10, -5, 0, 5, 10, 15, 20, 25, 30])
            state.append(temp_next24_bin)
        if len(obs) >= 11:
            temp_next48 = obs[10]
            temp_next48_bin = self._bucketize(temp_next48, [-10, -5, 0, 5, 10, 15, 20, 25, 30])
            state.append(temp_next48_bin)

        return tuple(state)

    def render(self):
        print(f"Step {self.current_step} | {self.current_time} | "
              f"Open: {self.n_open} | Resolved: {self.total_resolved} | "
              f"Reward: {self.total_reward:.1f}")


# ====================================================================
# Quick test
# ====================================================================
if __name__ == "__main__":
    env = BoilerComplaintEnv(
        csv_path="311_Service_Requests_from_2020_to_Present_20260303.csv",
        train_end_date="2024-12-31",
        mode="train"
    )

    obs, info = env.reset()
    print(f"\nInitial obs: {obs}")
    print(f"Obs space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    print(f"Discretized: {env.get_discretized_state(obs)}")

    # Run 10 random steps
    total_r = 0
    for i in range(10):
        action = env.action_space.sample()
        obs, reward, done, trunc, info = env.step(action)
        total_r += reward
        if i < 5:
            env.render()

    print(f"\n10-step random reward: {total_r:.2f}")
    print("Environment OK!")
