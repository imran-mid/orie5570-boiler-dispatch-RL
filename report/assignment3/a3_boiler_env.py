"""
Assignment 3 environment wrapper for the NYC 311 boiler complaint task.

This preserves Assignment 2 transition dynamics while exposing richer
telemetry and configurable reward weighting for Pareto experiments.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from boiler_env import BoilerComplaintEnv


class A3BoilerComplaintEnv(BoilerComplaintEnv):
    """Assignment 3 environment with weighted reward components."""

    DEFAULT_REWARD_WEIGHTS = {
        "speed_weight": 1.0,
        "cost_weight": 1.0,
        "retention_weight": 1.0,
    }

    def __init__(self, *args, reward_weights: Optional[Dict[str, float]] = None, **kwargs):
        merged = dict(self.DEFAULT_REWARD_WEIGHTS)
        if reward_weights:
            merged.update(reward_weights)
        self.reward_weights = merged
        super().__init__(*args, **kwargs)

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self.episode_action_cost = 0.0
        self.episode_resolved = 0
        self.episode_new_complaints = 0
        self.episode_recurrences = 0
        self.episode_resolution_hours: List[float] = []
        self.component_totals = {"speed": 0.0, "cost": 0.0, "retention": 0.0}
        self.weighted_component_totals = {"speed": 0.0, "cost": 0.0, "retention": 0.0}
        return obs, info

    def _build_step_info(
        self,
        action: int,
        action_cost: float,
        resolved_now: int,
        resolved_hours: List[float],
        new_recurrences: int,
        raw_components: Dict[str, float],
        weighted_components: Dict[str, float],
    ) -> Dict[str, object]:
        info = {
            "step": self.current_step,
            "time": str(self.current_time),
            "n_open": self.n_open,
            "total_resolved": self.total_resolved,
            "total_reward": self.total_reward,
            "action_name": self.ACTION_NAMES[action],
            "action_cost": float(action_cost),
            "resolved_now": int(resolved_now),
            "resolved_hours": [float(x) for x in resolved_hours],
            "new_recurrences": int(new_recurrences),
            "n_new": int(getattr(self, "_current_new", 0)),
            "reward_components": {
                "speed": float(raw_components["speed"]),
                "cost": float(raw_components["cost"]),
                "retention": float(raw_components["retention"]),
                "weighted_speed": float(weighted_components["speed"]),
                "weighted_cost": float(weighted_components["cost"]),
                "weighted_retention": float(weighted_components["retention"]),
            },
            "episode_totals": self.get_episode_metrics(),
        }
        return info

    def get_episode_metrics(self) -> Dict[str, float]:
        remediation_speed = (
            float(np.mean(self.episode_resolution_hours))
            if self.episode_resolution_hours
            else 0.0
        )
        housing_retention = 1.0 - (
            self.episode_recurrences / max(self.episode_new_complaints, 1)
        )
        return {
            "remediation_speed": float(remediation_speed),
            "cost": float(self.episode_action_cost),
            "housing_retention": float(housing_retention),
            "total_new_complaints": int(self.episode_new_complaints),
            "total_recurrences": int(self.episode_recurrences),
            "total_resolved": int(self.episode_resolved),
            "total_reward": float(self.total_reward),
            "reward_components": {
                "speed": float(self.component_totals["speed"]),
                "cost": float(self.component_totals["cost"]),
                "retention": float(self.component_totals["retention"]),
                "weighted_speed": float(self.weighted_component_totals["speed"]),
                "weighted_cost": float(self.weighted_component_totals["cost"]),
                "weighted_retention": float(self.weighted_component_totals["retention"]),
            },
        }

    def step(self, action):
        """Execute one hourly timestep with weighted reward components."""
        assert self.action_space.contains(action), f"Invalid action: {action}"

        month = self.current_time.month
        is_winter = month in [11, 12, 1, 2, 3]
        n_to_process = max(int(getattr(self, "_current_new", 0)), 0)

        action_cost = 0.0
        if n_to_process > 0:
            if action == self.DISPATCH_IMMEDIATE:
                action_cost = self.dispatch_cost * n_to_process
            elif action == self.SCHEDULE_INSPECTION:
                action_cost = self.schedule_cost * n_to_process
            elif action == self.REFER_OTHER_AGENCY:
                action_cost = self.refer_cost * n_to_process
            elif action == self.PREEMPTIVE_OUTREACH:
                action_cost = self.preemptive_cost * n_to_process

        speed_component = 0.0
        cost_component = -action_cost
        retention_component = 0.0
        resolved_now = 0
        resolved_hours: List[float] = []

        params = self.resolution_params[action]
        if n_to_process > 0:
            n_resolved_now = self.np_random.binomial(n_to_process, params["prob"])
            if params["avg_hours"] > 0 and n_resolved_now > 0:
                sampled_delay = max(1, int(self.np_random.exponential(params["avg_hours"])))
                resolve_step = self.current_step + sampled_delay
                self.pending_resolutions.append(
                    (resolve_step, n_resolved_now, params["avg_hours"], sampled_delay)
                )
            elif n_resolved_now > 0:
                self.n_open = max(0, self.n_open - n_resolved_now)
                self.total_resolved += n_resolved_now
                resolved_now += n_resolved_now
                resolved_hours.extend([0.0] * n_resolved_now)
                speed_component += n_resolved_now * self.resolution_reward * 0.2

        still_pending = []
        for entry in self.pending_resolutions:
            if len(entry) == 4:
                resolve_at, count, expected_hours, sampled_delay = entry
            else:
                resolve_at, count, expected_hours = entry
                sampled_delay = expected_hours

            if self.current_step >= resolve_at:
                self.n_open = max(0, self.n_open - count)
                self.total_resolved += count
                resolved_now += count
                resolved_hours.extend([float(sampled_delay)] * count)
                speed_component += count * self.resolution_reward
                if expected_hours <= 48:
                    speed_component += count * self.fast_resolution_bonus
            else:
                still_pending.append(entry)
        self.pending_resolutions = still_pending

        if self.n_open > 0:
            backlog_penalty = self.backlog_penalty_base * np.log1p(self.n_open)
            if is_winter:
                backlog_penalty *= self.winter_multiplier
            speed_component -= backlog_penalty

        if action in [self.CLOSE_NO_ACTION, self.REFER_OTHER_AGENCY]:
            recurrence_chance = 0.15
        elif action == self.PREEMPTIVE_OUTREACH:
            recurrence_chance = 0.02
        else:
            recurrence_chance = 0.08

        new_recurrences = self.np_random.binomial(n_to_process, recurrence_chance)
        self.n_recurrent += new_recurrences
        if new_recurrences > 0:
            retention_component -= new_recurrences * self.recurrence_penalty

        weighted_components = {
            "speed": self.reward_weights["speed_weight"] * speed_component,
            "cost": self.reward_weights["cost_weight"] * cost_component,
            "retention": self.reward_weights["retention_weight"] * retention_component,
        }
        reward = sum(weighted_components.values())

        self.current_step += 1
        self.current_time += pd.Timedelta(hours=1)
        self.total_reward += reward

        self.episode_action_cost += action_cost
        self.episode_resolved += resolved_now
        self.episode_new_complaints += n_to_process
        self.episode_recurrences += new_recurrences
        self.episode_resolution_hours.extend(resolved_hours)

        self.component_totals["speed"] += speed_component
        self.component_totals["cost"] += cost_component
        self.component_totals["retention"] += retention_component
        self.weighted_component_totals["speed"] += weighted_components["speed"]
        self.weighted_component_totals["cost"] += weighted_components["cost"]
        self.weighted_component_totals["retention"] += weighted_components["retention"]

        terminated = self.current_step >= self.max_steps
        truncated = False
        obs = self._get_obs()

        raw_components = {
            "speed": speed_component,
            "cost": cost_component,
            "retention": retention_component,
        }
        info = self._build_step_info(
            action=action,
            action_cost=action_cost,
            resolved_now=resolved_now,
            resolved_hours=resolved_hours,
            new_recurrences=new_recurrences,
            raw_components=raw_components,
            weighted_components=weighted_components,
        )
        return obs, reward, terminated, truncated, info
