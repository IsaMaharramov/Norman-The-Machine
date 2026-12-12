from __future__ import annotations

import gymnasium as gym
import numpy as np

from norman.control.pid import PIDController

FAST_LIMITS = ("overpower", "ramp_rate", "fuel_temperature", "steam_pressure")


class SafetyShield(gym.Wrapper):
    def __init__(self, env: gym.Env, fallback=None, protected=FAST_LIMITS):
        super().__init__(env)
        self.fallback = fallback or PIDController(boron_control=env.unwrapped.boron_control)
        self.protected = tuple(protected)
        self.interventions = 0
        self._obs = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.fallback.reset()
        self.interventions = 0
        self._obs = obs
        return obs, info

    def severity(self, prediction: dict) -> tuple[bool, int]:
        broken = prediction["violations"]
        return bool(prediction["trip"]), sum(bool(broken.get(limit)) for limit in self.protected)

    def choose(self, action, fallback_action) -> tuple[np.ndarray, bool]:
        plant = self.env.unwrapped
        dims = plant.action_space.shape[0]
        proposed = np.asarray(action, dtype=np.float32)
        options = [proposed] + [proposed * (tenth / 10) for tenth in range(9, 0, -1)]
        options += [np.asarray(fallback_action, dtype=np.float32)[:dims], np.zeros(dims, dtype=np.float32)]
        ranks = []
        for option in options:
            prediction = plant.peek(option)
            severity = self.severity(prediction)
            if severity == (False, 0):
                return option, option is not proposed
            ranks.append((severity, -prediction["reward"]))
        best = options[ranks.index(min(ranks))]
        return best, best is not proposed

    def step(self, action):
        fallback_action = self.fallback.act(self._obs)
        chosen, intervened = self.choose(action, fallback_action)
        self.interventions += int(intervened)
        obs, reward, terminated, truncated, info = self.env.step(chosen)
        info["shield_intervened"] = intervened
        info["shield_interventions"] = self.interventions
        self._obs = obs
        return obs, reward, terminated, truncated, info
