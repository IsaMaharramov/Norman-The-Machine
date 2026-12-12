from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from norman.control.pid import PIDConfig, PIDController, boron_for_rod_band
from norman.envs.load_follow import AXIAL_OBS, OBS


@dataclass
class CAOCConfig:
    gain: float = 0.3
    deadband: float = 0.5
    rod_low: float = 0.05
    rod_high: float = 0.6
    power: PIDConfig = field(default_factory=PIDConfig)


class CAOCController:
    name = "caoc"

    def __init__(self, config: CAOCConfig | None = None, boron_control: bool = True):
        self.cfg = config or CAOCConfig()
        self.boron_control = boron_control
        self.power_loop = PIDController(self.cfg.power, boron_control=False)

    def bind(self, env) -> None:
        if "delta_i_error_band" not in env.observation_names:
            raise ValueError("the caoc controller needs the axial core (core='axial')")

    def reset(self) -> None:
        self.power_loop.reset()

    def rod_reference(self, delta_i_error: float) -> float:
        c = self.cfg
        excess = math.copysign(max(abs(delta_i_error) - c.deadband, 0.0), delta_i_error)
        return float(np.clip(c.power.rod_reference + c.gain * excess, c.rod_low, c.rod_high))

    def act(self, obs: np.ndarray) -> np.ndarray:
        rod_cmd = float(self.power_loop.act(obs)[0])
        boron_cmd = 0.0
        if self.boron_control:
            p = self.cfg.power
            reference = self.rod_reference(float(obs[AXIAL_OBS["delta_i_error_band"]]))
            boron_cmd = boron_for_rod_band(float(obs[OBS["rod_insertion"]]), reference, p.rod_band, p.boron_gain)
        return np.array([rod_cmd, boron_cmd], dtype=np.float32)
