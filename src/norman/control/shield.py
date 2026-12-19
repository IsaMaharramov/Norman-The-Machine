from __future__ import annotations

import gymnasium as gym
import numpy as np

from norman.control.pid import PIDController

FAST_LIMITS = ("overpower", "ramp_rate", "fuel_temperature", "steam_pressure")
MODEL_COEFFICIENTS = ("alpha_fuel", "alpha_moderator", "boron_worth", "rod_bank_worth")


class SafetyShield(gym.Wrapper):
    def __init__(self, env: gym.Env, fallback=None, protected=FAST_LIMITS, margin: float = 0.0,
                 model_error: float = 0.0):
        super().__init__(env)
        self.fallback = fallback or PIDController(boron_control=env.unwrapped.boron_control)
        self.protected = tuple(protected)
        self.margin = margin
        self.model_error = model_error
        self.model = None
        self.interventions = 0
        self._obs = None
        self._rng = None

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.fallback.reset()
        self.interventions = 0
        if seed is not None or self._rng is None:
            self._rng = np.random.default_rng(seed)
        self.model = self._draw_model() if self.model_error else None
        self._obs = obs
        return obs, info

    def _draw_model(self):
        plant = self.env.unwrapped
        params = plant.reactor.params
        errors = self._rng.uniform(-self.model_error, self.model_error, len(MODEL_COEFFICIENTS))
        return plant.build_model(params.replace(**{
            name: getattr(params, name) * (1.0 + float(error))
            for name, error in zip(MODEL_COEFFICIENTS, errors, strict=True)
        }))

    def severity(self, prediction: dict) -> tuple[bool, int, int]:
        broken, close = (sum(bool(prediction[kind].get(limit)) for limit in self.protected)
                         for kind in ("violations", "inside_margin"))
        return bool(prediction["trip"]), broken, close

    def choose(self, action, fallback_action) -> tuple[np.ndarray, bool]:
        plant = self.env.unwrapped
        dims = plant.action_space.shape[0]
        proposed = np.asarray(action, dtype=np.float32)
        options = [proposed] + [proposed * (tenth / 10) for tenth in range(9, 0, -1)]
        options += [np.asarray(fallback_action, dtype=np.float32)[:dims], np.zeros(dims, dtype=np.float32)]
        if self.model is not None:
            self.model.follow(plant.reactor)
        ranks = []
        for option in options:
            prediction = plant.peek(option, self.model, self.margin)
            severity = self.severity(prediction)
            if not any(severity):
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
