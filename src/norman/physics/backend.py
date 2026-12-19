from __future__ import annotations

import warnings

import numpy as np

from norman.physics.params import ReactorParams
from norman.physics.reference import PythonReactor

try:
    from norman import _core
except ImportError:
    _core = None


def cpp_available() -> bool:
    return _core is not None


def to_native(native, source):
    for name in source.__dataclass_fields__:
        value = getattr(source, name)
        setattr(native, name, list(value) if isinstance(value, tuple) else value)
    return native


def native_params(params: ReactorParams):
    return to_native(_core.Params(), params)


class CppReactor:
    backend = "cpp"

    def __init__(self, params: ReactorParams | None = None):
        if _core is None:
            raise ImportError("the compiled extension norman._core is not built")
        self.params = params or ReactorParams()
        self.params.validate()
        self._r = _core.Reactor(native_params(self.params))

    @classmethod
    def wrap(cls, native, params: ReactorParams) -> CppReactor:
        reactor = object.__new__(cls)
        reactor.params, reactor._r = params, native
        return reactor

    def reset(self, power: float, rod: float, boron: float) -> None:
        self._r.reset(power, rod, boron)

    def set_load(self, load: float) -> None:
        self._r.set_load(float(load))

    def set_rod_worth_table(self, table) -> None:
        self._r.set_rod_worth_table([float(v) for v in table])

    def set_state(self, y, rod: float, boron: float, bias: float, time: float = 0.0) -> None:
        self._r.set_state(list(map(float, y)), rod, boron, bias, time)

    def follow(self, plant: CppReactor) -> None:
        self._r.follow(plant._r)

    def advance(self, duration: float, rod_command: float, boron_command: float,
                load: float | None = None) -> None:
        demand = -1.0 if load is None else float(load)
        self._r.advance(float(duration), float(rod_command), float(boron_command), demand)

    @property
    def state(self) -> np.ndarray:
        return np.asarray(self._r.state, dtype=float)

    @property
    def y(self) -> np.ndarray:
        return self.state

    power = property(lambda self: self._r.power)
    rod = property(lambda self: self._r.rod)
    boron = property(lambda self: self._r.boron)
    bias = property(lambda self: self._r.bias)
    time = property(lambda self: self._r.time)
    peak_power = property(lambda self: self._r.peak_power)
    load = property(lambda self: self._r.load)
    steam_power = property(lambda self: self._r.steam_power)
    inlet_temperature = property(lambda self: self._r.inlet_temperature)

    def reactivity(self) -> float:
        return self._r.reactivity()

    def reactivity_components(self) -> dict:
        return dict(self._r.reactivity_components())

    def derivatives(self, y, rod: float, boron: float) -> np.ndarray:
        return np.asarray(self._r.derivatives(list(map(float, y)), rod, boron))

    def copy(self) -> CppReactor:
        return self.wrap(self._r.copy(), self.params)


def make_reactor(params: ReactorParams | None = None, backend: str = "auto"):
    if backend == "cpp":
        return CppReactor(params)
    if backend == "python":
        return PythonReactor(params)
    if backend != "auto":
        raise ValueError("backend must be 'auto', 'cpp' or 'python'")
    if _core is not None:
        return CppReactor(params)
    warnings.warn(
        "norman._core is not built; using the slower SciPy backend. "
        "Install with `pip install .` to compile the C++ core.",
        RuntimeWarning,
        stacklevel=2,
    )
    return PythonReactor(params)
