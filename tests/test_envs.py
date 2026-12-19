import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from norman.envs.load_follow import OBS, LoadFollowEnv, tracking_penalty
from norman.envs.scenarios import SCENARIOS, make_profile


def test_registered_env_passes_gymnasium_checks():
    env = gym.make("Norman/LoadFollow-v1", hours=1.0)
    check_env(env.unwrapped, skip_render_check=True)


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_profiles_stay_in_operating_band(name):
    profile = make_profile(name, np.random.default_rng(0), 1440)
    assert profile.shape[0] >= 1441
    assert profile.min() >= 0.3 and profile.max() <= 1.0
    assert np.max(np.abs(np.diff(profile))) <= 0.05 + 1e-9


def test_same_seed_same_episode():
    def rollout(seed):
        env = LoadFollowEnv(scenario="random", cycle="random", hours=2.0, observation_noise=0.01)
        obs, _ = env.reset(seed=seed)
        out = [obs]
        for _ in range(30):
            obs, *_ = env.step(np.zeros(2))
            out.append(obs)
        return np.array(out)

    assert np.array_equal(rollout(7), rollout(7))
    assert not np.array_equal(rollout(7), rollout(8))


@pytest.mark.parametrize("options", [{}, {"core": "axial"}, {"secondary": True}])
def test_peek_predicts_the_next_step(options):
    env = LoadFollowEnv(scenario="fast_ramp", hours=3.0, **options)
    env.reset(seed=0)
    for k in range(130):
        action = np.array([-0.02, 0.5]) if k >= 120 else np.zeros(2)
        prediction = env.peek(action)
        _, reward, _, _, info = env.step(action)
        assert prediction["reward"] == reward
        assert prediction["violations"] == info["violations"]
    assert reward < 0


def test_peek_does_not_change_the_plant():
    env = LoadFollowEnv(hours=1.0)
    env.reset(seed=0)
    before = env.reactor.state
    prediction = env.peek(np.array([1.0, 1.0]))
    assert np.array_equal(env.reactor.state, before)
    obs, reward, terminated, *_ = env.step(np.array([1.0, 1.0]))
    assert prediction["power"] == pytest.approx(float(obs[OBS["power"]]))
    assert prediction["trip"] and terminated
    assert prediction["reward"] == reward


@pytest.mark.parametrize("options", [{}, {"core": "axial"}, {"secondary": True}])
def test_step_after_peek_reuses_the_prediction(options):
    plain, peeking = (LoadFollowEnv(scenario="fast_ramp", hours=3.0, **options) for _ in range(2))
    plain.reset(seed=0)
    peeking.reset(seed=0)
    for k in range(130):
        action = np.array([-0.02, 0.5]) if k >= 120 else np.zeros(2)
        peeking.peek(action)
        if k % 10 == 0:
            peeking.peek(np.array([0.3, -0.3]))
        before = peeking.reactor
        plain.step(action)
        peeking.step(action)
        assert (peeking.reactor is before) == (k % 10 == 0)
        assert np.array_equal(peeking.reactor.state, plain.reactor.state)
        assert (peeking.reactor.rod, peeking.reactor.boron, peeking.reactor.peak_power) == (
            plain.reactor.rod, plain.reactor.boron, plain.reactor.peak_power)


def test_runaway_withdrawal_trips_and_ends_episode():
    env = LoadFollowEnv(hours=2.0)
    env.reset(seed=0)
    terminated, reward, info = False, 0.0, {}
    for _ in range(env.steps):
        _, reward, terminated, truncated, info = env.step(np.array([1.0, 1.0]))
        if terminated or truncated:
            break
    assert terminated and info["trip"]
    demand = env.profile[env.t:env.steps + 1]
    zero_power = sum(env.reward_gamma ** j * tracking_penalty(d / env.error_scale) for j, d in enumerate(demand))
    assert reward == pytest.approx(-zero_power)
    with pytest.raises(RuntimeError):
        env.step(np.zeros(2))


@pytest.mark.parametrize(("design", "cycle", "safe", "trips"), [
    ("PWR", "BOC", 0.11, 0.13), ("PWR", "MOC", 0.155, 0.175), ("PWR", "EOC", 0.235, 0.26),
    ("SMR", "BOC", 0.07, 0.085), ("SMR", "MOC", 0.10, 0.12), ("SMR", "EOC", 0.155, 0.18),
])
def test_one_minute_withdrawal_margin_at_full_power(design, cycle, safe, trips):
    outcomes = []
    for speed in (safe, trips):
        env = LoadFollowEnv(scenario="eur_daily", cycle=cycle, design=design)
        env.reset(seed=1000)
        _, _, _, _, info = env.step(np.array([speed, 0.0], dtype=np.float32))
        outcomes.append(info["trip"])
    assert outcomes == [False, True]


def test_tracking_penalty_keeps_growing_outside_the_band():
    assert tracking_penalty(0.5) == pytest.approx(0.25)
    assert tracking_penalty(-1.0) == pytest.approx(1.0)
    assert tracking_penalty(np.e) == pytest.approx(3.0)
    x = np.linspace(0.0, 20.0, 4001)
    assert np.all(np.diff(tracking_penalty(x)) > 0.0)
    h = 1e-6
    left = (tracking_penalty(1.0) - tracking_penalty(1.0 - h)) / h
    right = (tracking_penalty(1.0 + h) - tracking_penalty(1.0)) / h
    assert left == pytest.approx(2.0, abs=1e-4)
    assert right == pytest.approx(2.0, abs=1e-4)
    assert tracking_penalty(20.0) > 2.5 * tracking_penalty(2.0)


def test_rods_only_mode_has_one_action():
    env = LoadFollowEnv(boron_control=False, hours=1.0)
    assert env.action_space.shape == (1,)
    env.reset(seed=0)
    boron = env.reactor.boron
    env.step(np.array([0.5]))
    assert env.reactor.boron == boron


def test_python_backend_runs():
    env = LoadFollowEnv(hours=0.25, backend="python")
    env.reset(seed=0)
    for _ in range(env.steps):
        env.step(np.zeros(2))
    assert env.reactor.backend == "python"


def test_smr_task_is_registered_and_uses_the_smr_plant():
    env = gym.make("Norman/SMRLoadFollow-v1", hours=1.0)
    check_env(env.unwrapped, skip_render_check=True)
    for randomize in (False, True):
        plant = LoadFollowEnv(design="smr", randomize=randomize, hours=0.25)
        plant.reset(seed=0)
        assert plant.reactor.params.rated_power == 160.0e6
        assert plant.reactor.params.flow_exponent == 0.5
        assert plant.limits.fuel_temperature == 478.0


def test_smr_runs_on_the_axial_core():
    env = gym.make("Norman/SMRAxialLoadFollow-v1", hours=1.0).unwrapped
    check_env(env, skip_render_check=True)
    env.reset(seed=0)
    assert env.axial.height == 200.0
    assert env.reactor.params.flow_exponent == 0.5
    assert env.reactor.axial_offset == pytest.approx(env.axial.design_axial_offset, abs=1e-6)


@pytest.mark.parametrize("kwargs", [{"design": "BWR"}, {"design": "SMR", "secondary": True},
                                    {"design": "SMR", "core": "axial", "secondary": True}])
def test_unsupported_design_combinations_are_rejected(kwargs):
    with pytest.raises(ValueError):
        LoadFollowEnv(**kwargs)


def test_random_training_scenario_often_holds_full_power():
    rng = np.random.default_rng(0)
    share = np.mean([np.mean(make_profile("random", rng, 1440) > 0.999) for _ in range(50)])
    assert 0.2 < share < 0.6
