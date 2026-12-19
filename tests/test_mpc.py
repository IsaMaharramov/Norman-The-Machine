import copy

import numpy as np
import pytest

from norman.control.mpc import MPCConfig, MPCController, native_rods
from norman.control.pid import PIDController, TavgController
from norman.envs.load_follow import OBS, OBS_NAMES, LoadFollowEnv
from norman.evaluation import make_controller, run_episode
from norman.physics import model
from norman.physics.backend import _core, cpp_available, make_reactor

pytestmark = pytest.mark.skipif(not cpp_available(), reason="C++ core not built")

TASKS = [{}, {"design": "SMR"}, {"secondary": True}, {"core": "axial"}]


def planning_problem(minutes=115, **task):
    env = LoadFollowEnv(scenario="fast_ramp", cycle="MOC", hours=6.0, **task)
    controller = MPCController(MPCConfig(iterations=0))
    controller.bind(env)
    obs, _ = env.reset(seed=0)
    for _ in range(minutes):
        obs, *_ = env.step(controller.act(obs))
    controller.plan = np.zeros(len(controller.plan))
    return env, controller, obs


def closed_loop_in_python(env, controller, obs, plan):
    plant = env.reactor
    point = getattr(plant, "point", plant)
    table = tuple(getattr(plant, "rod_worth_table", ()))
    m = make_reactor(point.params.replace(substep=controller.cfg.prediction_substep, rod_worth_table=table), "cpp")
    m.set_load(point.load)
    m.set_state(point.state, point.rod, point.boron, point.bias)
    inner = copy.deepcopy(controller.inner)
    offsets = (1.0, 15.0, 30.0, 60.0)
    values = [float(obs[OBS[name]]) for name in ("target_next", "target_15min", "target_30min", "target_60min")]
    power, rod, steam = [], [], []
    minute = 0
    for rate, length in zip(plan, controller.cfg.blocks_min, strict=True):
        for _ in range(length):
            seen = np.zeros(len(OBS_NAMES), dtype=np.float32)
            seen[OBS["power"]] = m.power
            seen[OBS["rod_insertion"]] = m.rod
            seen[OBS["coolant_temp_dev_10K"]] = (m.state[model.TC] - m.params.t_coolant_nominal) / 10.0
            for name, ahead in (("target_next", 1), ("target_15min", 15)):
                seen[OBS[name]] = np.interp(minute + ahead, offsets, values)
            minute += 1
            load = float(np.interp(minute, offsets, values)) if env.secondary else None
            m.advance(60.0, float(inner.act(seen)[0]), rate, load)
            power.append(m.power)
            rod.append(m.rod)
            steam.append(m.steam_power)
    return np.array(power), np.array(rod), np.array(steam)


def test_mpc_requires_an_environment():
    controller = MPCController()
    controller.reset()
    with pytest.raises(RuntimeError):
        controller.act(np.zeros(14, dtype=np.float32))


def test_harness_builds_and_binds_the_mpc():
    assert isinstance(make_controller("mpc"), MPCController)


@pytest.mark.parametrize("controller", [PIDController(boron_control=False), TavgController(boron_control=False)])
def test_native_rod_controllers_match_python(controller):
    rng = np.random.default_rng(2)
    native = native_rods(controller)
    commands = []
    for _ in range(300):
        target = rng.uniform(0.5, 1.0)
        obs = np.zeros(len(OBS_NAMES), dtype=np.float32)
        obs[OBS["power"]] = target + rng.normal(0.0, 0.01)
        obs[OBS["target_next"]] = target
        obs[OBS["target_15min"]] = target + rng.normal(0.0, 0.01)
        obs[OBS["rod_insertion"]] = rng.uniform(0.0, 1.0)
        obs[OBS["coolant_temp_dev_10K"]] = 1.6 * (target - 1.0) + rng.normal(0.0, 0.1)
        inputs = _core.RodInputs()
        inputs.power, inputs.target = obs[OBS["power"]], obs[OBS["target_next"]]
        inputs.target_15min, inputs.rod = obs[OBS["target_15min"]], obs[OBS["rod_insertion"]]
        inputs.coolant_deviation_10k = obs[OBS["coolant_temp_dev_10K"]]
        commands.append(float(controller.act(obs)[0]))
        assert native.act(inputs) == pytest.approx(commands[-1], abs=1e-6)
    assert np.mean(np.abs(commands) < 1.0) > 0.5


@pytest.mark.parametrize("task", TASKS)
def test_planner_simulates_the_closed_loop(task):
    env, controller, obs = planning_problem(**task)
    plan = [0.6, -0.2, 0.4, 0.0, -0.5, 0.3]
    trajectory = controller.planner(obs).simulate(plan)
    power, rod, steam = closed_loop_in_python(env, controller, obs, plan)
    assert len(power) == 240
    assert np.allclose(trajectory["power"], power, atol=1e-9)
    assert np.allclose(trajectory["rod"], rod, atol=1e-9)
    if env.secondary:
        assert np.allclose(trajectory["electric"], steam, atol=1e-9)
        assert trajectory["steam_pressure"].min() > 4.0


def test_prediction_matches_the_plant():
    env, controller, obs = planning_problem(minutes=0)
    trajectory = controller.planner(obs).simulate([0.5] * 6)
    for _ in range(5):
        obs, *_ = env.step(np.array([controller.inner.act(obs)[0], 0.5], dtype=np.float32))
    assert env.reactor.power == pytest.approx(trajectory["power"][4], abs=2e-3)


def test_sensitivities_are_finite_differences_on_any_number_of_threads():
    _, controller, obs = planning_problem()
    planner = controller.planner(obs)
    plan = np.array([0.2, -0.4, 1.0, 0.0, 0.5, -1.0])
    base = planner.residuals(plan)
    jacobian = planner.sensitivities(plan, base, 0.1, 1)
    assert jacobian.shape == (base.size, plan.size)
    for i in (0, 2):
        shifted = plan.copy()
        shifted[i] += 0.1 if plan[i] < 1.0 else -0.1
        assert np.allclose(jacobian[:, i], (planner.residuals(shifted) - base) / (shifted[i] - plan[i]), atol=1e-12)
    for threads in (0, 2, 6):
        assert np.array_equal(planner.sensitivities(plan, base, 0.1, threads), jacobian)


def test_planner_rejects_plans_of_the_wrong_length():
    _, controller, obs = planning_problem(minutes=0)
    planner = controller.planner(obs)
    with pytest.raises(ValueError):
        planner.residuals([0.0] * 5)
    with pytest.raises(ValueError):
        planner.sensitivities([0.0] * 6, [0.0] * 3, 0.1)


def test_a_prediction_that_fails_to_converge_is_penalized():
    reactor = _core.Reactor()
    reactor.set_state([float("nan")] * _core.STATE_SIZE, 0.25, 650.0, 0.0)
    config = _core.PlannerConfig()
    planner = _core.BoronPlanner(config, reactor, _core.PidRods(_core.PidRodConfig()), [1.0] * 4)
    residuals = planner.residuals([0.0] * 6)
    assert residuals.size == 4 * planner.steps + 6
    assert np.all(residuals == config.failure_penalty)


def test_optimizer_lowers_the_planning_cost():
    _, controller, obs = planning_problem()
    planner = controller.planner(obs)
    before = planner.residuals(controller.plan)
    controller.cfg.iterations = 2
    controller.optimize(planner)
    after = planner.residuals(controller.plan)
    assert after @ after < before @ before


@pytest.mark.parametrize("secondary", [False, True])
def test_mpc_runs_a_short_episode_safely(secondary):
    env = LoadFollowEnv(scenario="eur_daily", cycle="MOC", hours=1.0, secondary=secondary)
    _, metrics = run_episode(env, MPCController(), seed=0)
    assert not metrics["trip"]
    assert metrics["cost_steps"] == 0
    assert metrics["rmse_pct"] < 0.5
