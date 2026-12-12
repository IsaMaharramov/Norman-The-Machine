from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from norman.control.pid import PIDConfig, PIDController
from norman.envs.load_follow import AXIAL_OBS, OBS


@dataclass
class CAOCConfig(PIDConfig):
    delta_i_gain: float = 0.3
    delta_i_deadband: float = 0.5
    rod_low: float = 0.05
    rod_high: float = 0.6
    extrapolation_fraction: float = 0.02


class CAOCController(PIDController):
    name = "caoc"

    def __init__(self, config: CAOCConfig | None = None, boron_control: bool = True):
        super().__init__(config or CAOCConfig(), boron_control)

    def bind(self, env) -> None:
        if "delta_i_error_band" not in env.observation_names:
            raise ValueError("the caoc controller needs the axial core (core='axial')")

    def bank_reference(self, obs: np.ndarray) -> float:
        c = self.cfg
        error = float(obs[AXIAL_OBS["delta_i_error_band"]])
        excess = math.copysign(max(abs(error) - c.delta_i_deadband, 0.0), error)
        return float(np.clip(c.rod_reference + c.delta_i_gain * excess, c.rod_low, c.rod_high))

    def differential_worth(self, obs: np.ndarray) -> float:
        c = self.cfg
        offset = 0.1 * float(obs[AXIAL_OBS["axial_offset_10pct"]])
        depth = (float(obs[OBS["rod_insertion"]]) + c.extrapolation_fraction) / (1.0 + 2.0 * c.extrapolation_fraction)
        flux = math.sin(math.pi * depth) + offset * math.sin(2.0 * math.pi * depth)
        return max(2.0 * c.rod_worth_pcm * flux**2 / (1.0 + offset**2), 0.05 * c.rod_worth_pcm)
