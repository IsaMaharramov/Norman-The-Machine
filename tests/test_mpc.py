import numpy as np
import pytest

from norman.control.mpc import MPCConfig, MPCController
from norman.envs.load_follow import LoadFollowEnv
from norman.evaluation import make_controller, run_episode
from norman.physics.backend import cpp_available

needs_cpp = pytest.mark.skipif(not cpp_available(), reason="C++ core not built")


def test_mpc_requires_an_environment():
    controller = MPCController()
    controller.reset()
    with pytest.raises(RuntimeError):
        controller.act(np.zeros(14, dtype=np.float32))


def test_harness_builds_and_binds_the_mpc():
    assert isinstance(make_controller("mpc"), MPCController)


@needs_cpp
def test_optimizer_lowers_the_planning_cost():
    env = LoadFollowEnv(scenario="fast_ramp", cycle="MOC", hours=6.0)
    controller = MPCController(MPCConfig(iterations=0))
    controller.bind(env)
    obs, _ = env.reset(seed=0)
    controller.reset()
    for _ in range(115):
        obs, *_ = env.step(controller.act(obs))
    controller.inner = controller.inner or controller._new_inner()
    demand = controller._demand(obs)
    controller.model = controller.model or controller._build_model()
    before = controller._residuals(np.zeros(len(controller.blocks)), demand, controller.inner)
    controller.cfg.iterations = 2
    controller.plan = np.zeros(len(controller.blocks))
    controller._optimize(obs)
    after = controller._residuals(controller.plan, demand, controller.inner)
    assert after @ after < before @ before


@needs_cpp
@pytest.mark.parametrize("secondary", [False, True])
def test_mpc_runs_a_short_episode_safely(secondary):
    env = LoadFollowEnv(scenario="eur_daily", cycle="MOC", hours=1.0, secondary=secondary)
    _, metrics = run_episode(env, MPCController(), seed=0)
    assert not metrics["trip"]
    assert metrics["cost_steps"] == 0
    assert metrics["rmse_pct"] < 0.5


@needs_cpp
def test_prediction_matches_the_plant_without_control():
    env = LoadFollowEnv(scenario="eur_daily", cycle="MOC", hours=1.0)
    controller = MPCController()
    controller.bind(env)
    obs, _ = env.reset(seed=0)
    controller.reset()
    controller.model = controller._build_model()
    controller.inner = controller._new_inner()
    plan = np.full(len(controller.blocks), 0.5)
    traj = controller._rollout(plan, controller._demand(obs), controller.inner)
    inner = controller._new_inner()
    for _ in range(int(controller.blocks[0])):
        obs, *_ = env.step(np.array([inner.act(obs)[0], 0.5], dtype=np.float32))
    assert env.reactor.power == pytest.approx(traj["power"][int(controller.blocks[0]) - 1], abs=2e-3)
