from __future__ import annotations

import importlib
import time

from norman.agents import ALGORITHMS
from norman.control.caoc import CAOCController
from norman.control.pid import HoldController, PIDController, TavgController
from norman.control.shield import SafetyShield
from norman.envs.load_follow import LoadFollowEnv
from norman.evaluation.metrics import aggregate, episode_metrics

CYCLES = ("BOC", "MOC", "EOC")


def make_controller(name: str, checkpoint: str | None = None, boron_control: bool = True):
    if name == "pid":
        return PIDController(boron_control=boron_control)
    if name == "caoc":
        return CAOCController(boron_control=boron_control)
    if name == "mpc":
        from norman.control.mpc import MPCController

        return MPCController(boron_control=boron_control)
    if name == "tavg":
        return TavgController(boron_control=boron_control)
    if name == "hold":
        return HoldController()
    if name in ALGORITHMS:
        if not checkpoint:
            raise SystemExit(f"--checkpoint is required for the {name} controller")
        from norman.agents import load_agent

        agent = load_agent(checkpoint)
        if agent.name != name:
            raise SystemExit(f"{checkpoint} holds a {agent.name} agent, not {name}")
        return agent
    if ":" in name:
        module, attr = name.split(":", 1)
        return getattr(importlib.import_module(module), attr)()
    raise SystemExit(f"unknown controller '{name}'")


def run_episode(env, controller, seed: int):
    if hasattr(controller, "bind"):
        controller.bind(env.unwrapped)
    obs, _ = env.reset(seed=seed)
    controller.reset()
    done = False
    info = {}
    while not done:
        action = controller.act(obs)[: env.action_space.shape[0]]
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    plant = env.unwrapped
    metrics = episode_metrics(
        plant.history, plant.steps, plant.minutes_per_step,
        rated_power_mw=plant.reactor.params.rated_power / 1e6,
        interventions=info.get("shield_interventions", 0),
    )
    return plant.history, metrics


def evaluate(controller_name: str, scenarios, cycles, seeds, shield: bool = False,
             checkpoint: str | None = None, backend: str = "auto", hours: float = 24.0,
             boron_control: bool = True, verbose: bool = True, core: str = "point",
             secondary: bool = False, design: str = "PWR", shield_margin: float = 0.0,
             shield_model_error: float = 0.0) -> list[dict]:
    rows = []
    controller = make_controller(controller_name, checkpoint, boron_control)
    for scenario in scenarios:
        for cycle in cycles:
            env = LoadFollowEnv(scenario=scenario, cycle=cycle, backend=backend, hours=hours,
                                boron_control=boron_control, core=core, secondary=secondary,
                                design=design)
            if shield:
                env = SafetyShield(env, margin=shield_margin, model_error=shield_model_error)
            for seed in seeds:
                start = time.perf_counter()
                _, m = run_episode(env, controller, seed)
                row = {"scenario": scenario, "cycle": cycle, "seed": seed, "core": core,
                       "secondary": secondary, **m,
                       "wall_s": time.perf_counter() - start}
                rows.append(row)
                if verbose:
                    print(f"  {scenario:<19} {cycle} seed={seed}  rmse={m['rmse_pct']:.2f}%  "
                          f"max={m['max_abs_error_pct']:.2f}%  cost={m['cost_steps']}  trip={m['trip']}", flush=True)
    return rows


def markdown_table(name: str, rows: list[dict]) -> str:
    axial = "delta_i_rms_pct" in rows[0]
    head = (f"| {name} | RMSE % | max err % | within 1% | energy deficit MWh | rod strokes | "
            "dilution ppm | boration ppm | cost steps | trips |")
    rule = "|---|---|---|---|---|---|---|---|---|---|"
    plant = "tavg_rms_k" in rows[0]
    if axial:
        head += " dI rms % | dI violations | max Fz |"
        rule += "---|---|---|"
    if plant:
        head += " Tavg rms K | Tavg max K | steam MPa |"
        rule += "---|---|---|"
    lines = [head, rule]
    for scenario in dict.fromkeys(r["scenario"] for r in rows):
        subset = [r for r in rows if r["scenario"] == scenario]
        a = aggregate(subset)
        line = (
            f"| {scenario} | {a['rmse_pct']:.2f} | {a['max_abs_error_pct']:.2f} | "
            f"{a['time_within_1pct'] * 100:.1f}% | {a['energy_deficit_mwh']:.0f} | "
            f"{a['rod_travel_strokes']:.2f} | {a['boron_dilution_ppm']:.1f} | {a['boration_ppm']:.1f} | "
            f"{a['cost_steps']:.1f} | {a['trips']}/{a['episodes']} |"
        )
        if axial:
            dev = sum(r["delta_i_rms_pct"] for r in subset) / len(subset)
            viol = sum(r["viol_axial_offset"] for r in subset) / len(subset)
            fz = max(r["max_peaking"] for r in subset)
            line += f" {dev:.2f} | {viol:.1f} | {fz:.2f} |"
        if plant:
            rms = sum(r["tavg_rms_k"] for r in subset) / len(subset)
            peak = max(r["tavg_max_k"] for r in subset)
            low = min(r["steam_pressure_min"] for r in subset)
            high = max(r["steam_pressure_max"] for r in subset)
            line += f" {rms:.2f} | {peak:.1f} | {low:.2f}-{high:.2f} |"
        lines.append(line)
    return "\n".join(lines)
