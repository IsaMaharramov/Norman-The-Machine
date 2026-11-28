from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
from scipy.optimize import lsq_linear

from norman.control.pid import PIDController, TavgController
from norman.envs.load_follow import OBS, OBS_NAMES
from norman.physics import model
from norman.physics.backend import make_reactor
from norman.physics.water import saturation_pressure


@dataclass
class MPCConfig:
    blocks_min: tuple = (5, 10, 15, 30, 60, 120)
    replan_steps: int = 5
    prediction_substep: float = 2.0
    iterations: int = 2
    fd_step: float = 0.1
    tracking_scale: float = 0.01
    ramp_limit: float = 0.045
    overpower_limit: float = 1.03
    rod_low: float = 0.08
    rod_high: float = 0.5
    rod_scale: float = 0.02
    tavg_scale: float = 1.0
    pressure_low: float = 5.8
    pressure_high: float = 7.8
    boron_weight: float = 0.3
    failure_penalty: float = 1e4


class MPCController:
    name = "mpc"

    def __init__(self, config: MPCConfig | None = None, boron_control: bool = True):
        self.cfg = config or MPCConfig()
        self.boron_control = boron_control
        self.env = None
        self.model = None
        self.inner = None
        self.blocks = np.asarray(self.cfg.blocks_min, dtype=float)
        self.plan = np.zeros(len(self.blocks))
        self.step = 0

    def bind(self, env) -> None:
        self.env = env

    def reset(self) -> None:
        self.model = None
        self.inner = None
        self.plan = np.zeros(len(self.blocks))
        self.step = 0

    def _source(self):
        reactor = self.env.reactor
        return reactor.point if hasattr(reactor, "point") else reactor

    def _new_inner(self):
        if self.env.secondary:
            return TavgController(boron_control=False)
        return PIDController(boron_control=False)

    def _build_model(self):
        source = self._source()
        params = source.params.replace(substep=self.cfg.prediction_substep, rod_worth_table=())
        return make_reactor(params, getattr(source, "backend", "auto"))

    def _demand(self, obs: np.ndarray):
        offsets = np.array([0.0, 1.0, 15.0, 30.0, 60.0])
        values = np.array([obs[OBS["target_next"]], obs[OBS["target_next"]], obs[OBS["target_15min"]],
                           obs[OBS["target_30min"]], obs[OBS["target_60min"]]], dtype=float)
        return lambda minutes: float(np.interp(minutes, offsets, values))

    def _inner_obs(self, m, demand, minute: float) -> np.ndarray:
        obs = np.zeros(len(OBS_NAMES), dtype=np.float32)
        p = m.params
        obs[OBS["power"]] = m.power
        obs[OBS["target_next"]] = demand(minute + 1.0)
        obs[OBS["target_15min"]] = demand(minute + 15.0)
        obs[OBS["target_30min"]] = demand(minute + 30.0)
        obs[OBS["target_60min"]] = demand(minute + 60.0)
        obs[OBS["rod_insertion"]] = m.rod
        obs[OBS["coolant_temp_dev_10K"]] = (m.state[model.TC] - p.t_coolant_nominal) / 10.0
        return obs

    def _rollout(self, boron_plan: np.ndarray, demand, inner) -> dict | None:
        source = self._source()
        m = self.model
        m.set_state(source.state, source.rod, source.boron, source.bias, 0.0)
        table = getattr(self.env.reactor, "rod_worth_table", None)
        if table is not None:
            m.set_rod_worth_table(table)
        secondary = m.params.secondary
        if secondary:
            m.set_load(source.load)
        inner = copy.deepcopy(inner)
        interval = self.env.control_interval
        minutes_per_step = interval / 60.0
        out = {"power": [], "peak": [], "rod": [], "target": [], "tavg": [], "pressure": [], "electric": []}
        minute = 0.0
        try:
            for j, length in enumerate(self.blocks):
                for _ in range(max(1, int(round(length / minutes_per_step)))):
                    rod_cmd = float(inner.act(self._inner_obs(m, demand, minute))[0])
                    minute += minutes_per_step
                    target = demand(minute)
                    m.advance(interval, rod_cmd, boron_plan[j], target if secondary else None)
                    out["power"].append(m.power)
                    out["peak"].append(m.peak_power)
                    out["rod"].append(m.rod)
                    out["target"].append(target)
                    if secondary:
                        y = m.state
                        out["tavg"].append(y[model.TC] - m.params.tavg_reference(target))
                        out["pressure"].append(saturation_pressure(y[model.TS]))
                        out["electric"].append(m.steam_power)
        except RuntimeError:
            return None
        return {k: np.asarray(v) for k, v in out.items()}

    def _residuals(self, boron_plan: np.ndarray, demand, inner, size: int | None = None) -> np.ndarray:
        c = self.cfg
        traj = self._rollout(boron_plan, demand, inner)
        if traj is None:
            return np.full(size or 1, c.failure_penalty)
        power, target = traj["power"], traj["target"]
        previous = np.concatenate([[self._source().power], power[:-1]])
        minutes = self.env.control_interval / 60.0
        ramp = np.maximum(np.abs(power - previous) / minutes - c.ramp_limit, 0.0) / 0.005
        overpower = np.maximum(traj["peak"] - c.overpower_limit, 0.0) / 0.005
        rod = traj["rod"]
        band = (np.maximum(rod - c.rod_high, 0.0) + np.maximum(c.rod_low - rod, 0.0)) / c.rod_scale
        parts = [ramp, overpower, band]
        if len(traj["tavg"]):
            parts.append(traj["tavg"] / c.tavg_scale)
            parts.append((traj["electric"] - target) / c.tracking_scale)
            pressure = traj["pressure"]
            parts.append((np.maximum(pressure - c.pressure_high, 0.0)
                          + np.maximum(c.pressure_low - pressure, 0.0)) / 0.05)
        else:
            parts.append((power - target) / c.tracking_scale)
        parts.append(c.boron_weight * boron_plan)
        return np.concatenate(parts)

    def _optimize(self, obs: np.ndarray) -> None:
        c = self.cfg
        if self.model is None:
            self.model = self._build_model()
        demand = self._demand(obs)
        u = np.clip(self.plan, -1.0, 1.0)
        r0 = self._residuals(u, demand, self.inner)
        cost0 = float(r0 @ r0)
        for _ in range(c.iterations):
            jac = np.empty((r0.size, u.size))
            for i in range(u.size):
                h = c.fd_step if u[i] + c.fd_step <= 1.0 else -c.fd_step
                trial = u.copy()
                trial[i] += h
                jac[:, i] = (self._residuals(trial, demand, self.inner, r0.size) - r0) / h
            delta = lsq_linear(jac, -r0, bounds=(-1.0 - u, 1.0 - u)).x
            improved = False
            for scale in (1.0, 0.5, 0.25):
                candidate = np.clip(u + scale * delta, -1.0, 1.0)
                r1 = self._residuals(candidate, demand, self.inner, r0.size)
                cost1 = float(r1 @ r1)
                if cost1 < cost0:
                    u, r0, cost0, improved = candidate, r1, cost1, True
                    break
            if not improved:
                break
        self.plan = u

    def act(self, obs: np.ndarray) -> np.ndarray:
        if self.env is None:
            raise RuntimeError("MPCController needs bind(env) before act()")
        if self.inner is None:
            self.inner = self._new_inner()
        if self.boron_control and self.step % self.cfg.replan_steps == 0:
            self._optimize(obs)
        rod_cmd = float(self.inner.act(obs)[0])
        self.step += 1
        boron_cmd = float(self.plan[0]) if self.boron_control else 0.0
        return np.array([rod_cmd, boron_cmd], dtype=np.float32)
