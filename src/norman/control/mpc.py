from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import lsq_linear

from norman.control.pid import PIDController, TavgController
from norman.envs.load_follow import OBS
from norman.physics.backend import CppReactor, _core


@dataclass
class MPCConfig:
    blocks_min: tuple = (5, 10, 15, 30, 60, 120)
    replan_steps: int = 5
    prediction_substep: float = 2.0
    iterations: int = 2
    fd_step: float = 0.1
    threads: int = 0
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


def fill_native(native, source, **values):
    for name in dir(native):
        if not name.startswith("_"):
            setattr(native, name, values[name] if name in values else getattr(source, name))
    return native


def native_rods(controller):
    if isinstance(controller, TavgController):
        return _core.TavgRods(fill_native(_core.TavgRodConfig(), controller.cfg))
    return _core.PidRods(fill_native(_core.PidRodConfig(), controller.cfg), controller.integral)


class MPCController:
    name = "mpc"

    def __init__(self, config: MPCConfig | None = None, boron_control: bool = True):
        if _core is None:
            raise ImportError("the mpc controller needs the compiled extension norman._core")
        self.cfg = config or MPCConfig()
        self.boron_control = boron_control
        self.env = None
        self.inner = None
        self.reset()

    def bind(self, env) -> None:
        self.env = env
        self.inner = (TavgController if env.secondary else PIDController)(boron_control=False)

    def reset(self) -> None:
        if self.inner is not None:
            self.inner.reset()
        self.plan = np.zeros(len(self.cfg.blocks_min))
        self.step = 0

    def planner(self, obs: np.ndarray):
        interval = self.env.control_interval
        config = fill_native(
            _core.PlannerConfig(), self.cfg, interval_s=interval,
            block_steps=[max(1, round(60.0 * length / interval)) for length in self.cfg.blocks_min],
        )
        plant = self.env.reactor
        point = getattr(plant, "point", plant)
        model = CppReactor(point.params.replace(
            substep=self.cfg.prediction_substep, rod_worth_table=tuple(getattr(plant, "rod_worth_table", ())),
        ))
        model.set_load(point.load)
        model.set_state(point.state, point.rod, point.boron, point.bias)
        preview = [float(obs[OBS[name]]) for name in ("target_next", "target_15min", "target_30min", "target_60min")]
        return _core.BoronPlanner(config, model._r, native_rods(self.inner), preview)

    def optimize(self, planner) -> None:
        c = self.cfg
        u = np.clip(self.plan, -1.0, 1.0)
        r0 = planner.residuals(u)
        cost0 = float(r0 @ r0)
        for _ in range(c.iterations):
            jac = planner.sensitivities(u, r0, c.fd_step, c.threads)
            delta = lsq_linear(jac, -r0, bounds=(-1.0 - u, 1.0 - u)).x
            improved = False
            for scale in (1.0, 0.5, 0.25):
                candidate = np.clip(u + scale * delta, -1.0, 1.0)
                r1 = planner.residuals(candidate)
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
        if self.boron_control and self.step % self.cfg.replan_steps == 0:
            self.optimize(self.planner(obs))
        rod_cmd = float(self.inner.act(obs)[0])
        self.step += 1
        boron_cmd = float(self.plan[0]) if self.boron_control else 0.0
        return np.array([rod_cmd, boron_cmd], dtype=np.float32)
