from __future__ import annotations

import math

import numpy as np

from norman.physics import model
from norman.physics.axial import AxialParams, CppAxialCore, make_axial_core
from norman.physics.backend import CppReactor, _core, make_reactor, native_params, to_native
from norman.physics.params import ReactorParams

ROD_TABLE_POINTS = 21


class AxialPlant:
    state = property(lambda self: self.point.state)
    power = property(lambda self: self.point.power)
    rod = property(lambda self: self.point.rod)
    boron = property(lambda self: self.point.boron)
    bias = property(lambda self: self.point.bias)
    time = property(lambda self: self.point.time)
    load = property(lambda self: self.point.load)
    steam_power = property(lambda self: self.point.steam_power)
    inlet_temperature = property(lambda self: self.point.inlet_temperature)
    axial_offset = property(lambda self: self.core.axial_offset)
    xenon_axial_offset = property(lambda self: self.core.xenon_axial_offset)
    peaking = property(lambda self: self.core.peaking)
    shape = property(lambda self: self.core.shape)

    @property
    def delta_i(self) -> float:
        return self.core.axial_offset * self.point.power

    @property
    def delta_i_target(self) -> float:
        return self.axial.design_axial_offset * self.point.power

    def reactivity(self) -> float:
        return self.point.reactivity()

    def reactivity_components(self) -> dict:
        out = self.point.reactivity_components()
        out["bias"] = self.base_bias
        out["shape"] = self.shape_correction
        return out


class PythonAxialPlant(AxialPlant):
    def __init__(self, params: ReactorParams | None = None, axial: AxialParams | None = None,
                 backend: str = "python", coupling_interval: float = 5.0):
        if coupling_interval <= 0.0:
            raise ValueError("coupling_interval must be positive")
        self.point = make_reactor(params, backend)
        self.params = self.point.params
        self.core = make_axial_core(self.params, axial, backend)
        self.axial = self.core.axial
        self.backend = self.point.backend
        self.coupling_interval = coupling_interval
        self.base_bias = 0.0
        self.shape_correction = 0.0
        self.reactivity_offset = 0.0
        self.peak_power = 1.0

    def reset(self, power: float, rod: float, boron: float) -> None:
        self.point.reset(power, rod, boron)
        self.base_bias = self.point.bias
        self.shape_correction = 0.0
        self.reactivity_offset = 0.0
        self.core.initialize(power, self.point.rod, self.point.boron)
        self._install_rod_worth()
        self.peak_power = self.point.power

    def advance(self, duration: float, rod_command: float, boron_command: float,
                load: float | None = None) -> None:
        self._install_rod_worth()
        steps = max(1, math.ceil(duration / self.coupling_interval - 1e-9))
        h = duration / steps
        load0 = self.point.load
        peak = self.point.power
        for k in range(steps):
            start = self.point.power
            demand = None if load is None else load0 + (load - load0) * (k + 1) / steps
            self.point.advance(h, rod_command, boron_command, demand)
            peak = max(peak, self.point.peak_power)
            self.core.advance_poisons(h, 0.5 * (start + self.point.power))
            self._update_core()
            self._synchronize()
        self.peak_power = peak

    def follow(self, plant: AxialPlant) -> None:
        core = plant.core
        self.core.set_poisons(core.iodine, core.xenon, core.promethium, core.samarium)
        self.point.follow(plant.point)
        self._update_core()
        self.reactivity_offset = plant.reactivity() - self.core.reactivity
        self.shape_correction = self.point.bias - self.base_bias
        self.peak_power = self.point.power

    def _update_core(self) -> None:
        p, y, inlet = self.params, self.point.state, self.point.inlet_temperature
        coolant = (y[model.TC] - inlet) / (p.t_coolant_nominal - p.t_inlet)
        fuel = (y[model.TF] - y[model.TC]) / (p.t_fuel_nominal - p.t_coolant_nominal)
        self.core.update(self.point.power, self.point.rod, self.point.boron, coolant, fuel, inlet)

    def _install_rod_worth(self) -> None:
        self.rod_worth_table = self.core.rod_worth_curve(ROD_TABLE_POINTS, self.point.boron)
        self.point.set_rod_worth_table(self.rod_worth_table)
        self._synchronize()

    def _synchronize(self) -> None:
        rho_point = self.point.reactivity() - self.shape_correction
        self.shape_correction = self.core.reactivity + self.reactivity_offset - rho_point
        self.point.set_state(self.point.state, self.point.rod, self.point.boron,
                             self.base_bias + self.shape_correction, self.point.time)

    def copy(self) -> PythonAxialPlant:
        clone = object.__new__(PythonAxialPlant)
        clone.__dict__.update(self.__dict__)
        clone.point = self.point.copy()
        clone.core = self.core.copy()
        return clone


class CppAxialPlant(AxialPlant):
    backend = "cpp"

    def __init__(self, params: ReactorParams | None = None, axial: AxialParams | None = None,
                 coupling_interval: float = 5.0):
        if _core is None:
            raise ImportError("the compiled extension norman._core is not built")
        self.params = params or ReactorParams()
        self.axial = axial or AxialParams()
        self.params.validate()
        self.axial.validate()
        self._attach(_core.AxialPlant(native_params(self.params), to_native(_core.AxialParams(), self.axial),
                                      float(coupling_interval)))

    def _attach(self, native) -> None:
        self._p = native
        self.point = CppReactor.wrap(native.point, self.params)
        self.core = CppAxialCore.wrap(native.core, self.params, self.axial)

    coupling_interval = property(lambda self: self._p.coupling_interval)
    base_bias = property(lambda self: self._p.base_bias)
    shape_correction = property(lambda self: self._p.shape_correction)
    peak_power = property(lambda self: self._p.peak_power)
    rod_worth_table = property(lambda self: np.asarray(self._p.rod_worth_table))

    def reset(self, power: float, rod: float, boron: float) -> None:
        self._p.reset(float(power), float(rod), float(boron))

    def advance(self, duration: float, rod_command: float, boron_command: float,
                load: float | None = None) -> None:
        self._p.advance(float(duration), float(rod_command), float(boron_command),
                        -1.0 if load is None else float(load))

    def follow(self, plant: CppAxialPlant) -> None:
        self._p.follow(plant._p)

    def copy(self) -> CppAxialPlant:
        clone = object.__new__(CppAxialPlant)
        clone.params, clone.axial = self.params, self.axial
        clone._attach(self._p.copy())
        return clone


def make_axial_plant(params: ReactorParams | None = None, axial: AxialParams | None = None,
                     backend: str = "auto", coupling_interval: float = 5.0) -> AxialPlant:
    if backend == "cpp" or (backend == "auto" and _core is not None):
        return CppAxialPlant(params, axial, coupling_interval)
    return PythonAxialPlant(params, axial, backend, coupling_interval)
