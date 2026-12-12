import numpy as np
import pytest

from norman.control.caoc import CAOCController
from norman.control.pid import PIDController
from norman.control.shield import SafetyShield
from norman.envs.load_follow import AXIAL_OBS, AXIAL_OBS_NAMES, OBS, OBS_NAMES, LoadFollowEnv
from norman.evaluation import run_episode


@pytest.mark.parametrize("cycle", ["BOC", "MOC", "EOC"])
def test_pid_follows_the_eur_daily_cycle(cycle):
    env = LoadFollowEnv(scenario="eur_daily", cycle=cycle)
    _, m = run_episode(env, PIDController(), seed=0)
    assert not m["trip"]
    assert m["cost_steps"] == 0
    assert m["rmse_pct"] < 0.5


def axial_observation(delta_i_error, rod):
    obs = np.zeros(len(OBS_NAMES) + len(AXIAL_OBS_NAMES), dtype=np.float32)
    for name in ("power", "target_next", "target_15min"):
        obs[OBS[name]] = 1.0
    obs[OBS["rod_insertion"]] = rod
    obs[AXIAL_OBS["delta_i_error_band"]] = delta_i_error
    return obs


def test_caoc_moves_the_bank_toward_the_axial_offset_target():
    controller = CAOCController()
    controller.reset()
    assert controller.act(axial_observation(0.4, 0.25))[1] == 0.0
    assert controller.act(axial_observation(1.0, 0.25))[1] > 0.0
    assert controller.act(axial_observation(-1.0, 0.25))[1] < 0.0
    assert controller.act(axial_observation(1.0, controller.rod_reference(1.0)))[1] == 0.0


@pytest.mark.parametrize("secondary", [False, True])
def test_caoc_needs_the_axial_core(secondary):
    with pytest.raises(ValueError, match="axial core"):
        run_episode(LoadFollowEnv(hours=0.5, secondary=secondary), CAOCController(), seed=0)


def test_caoc_holds_the_axial_offset_band_that_the_pid_leaves():
    env = LoadFollowEnv(scenario="eur_daily", cycle="EOC", core="axial", design="SMR")
    _, pid = run_episode(env, PIDController(), seed=0)
    _, caoc = run_episode(env, CAOCController(), seed=0)
    assert pid["viol_axial_offset"] > 300
    assert caoc["viol_axial_offset"] == 0
    assert caoc["rmse_pct"] < 0.3
    assert not caoc["trip"]


class Reckless:
    def reset(self):
        pass

    def act(self, obs):
        return np.array([1.0, 1.0], dtype=np.float32)


def test_reckless_controller_trips_without_shield():
    _, m = run_episode(LoadFollowEnv(hours=3.0), Reckless(), seed=0)
    assert m["trip"]


def test_shield_prevents_the_trip():
    env = SafetyShield(LoadFollowEnv(hours=3.0))
    _, m = run_episode(env, Reckless(), seed=0)
    assert not m["trip"]
    assert m["shield_interventions"] > 0
    assert m["rmse_pct"] < 1.0


def test_sac_agent_roundtrip(tmp_path):
    torch = pytest.importorskip("torch")
    from norman.agents.sac import ReplayBuffer, SACAgent, SACConfig

    env = LoadFollowEnv(hours=0.5)
    obs, _ = env.reset(seed=0)
    agent = SACAgent(env.observation_space.shape[0], 2, SACConfig(batch_size=8, hidden=32), device="cpu")
    buf = ReplayBuffer(env.observation_space.shape[0], 2, 100)
    rng = np.random.default_rng(0)
    for _ in range(16):
        a = agent.act(obs, deterministic=False)
        assert a.shape == (2,) and np.all(np.abs(a) <= 1.0)
        nxt, r, term, trunc, _ = env.step(a)
        buf.add(obs, a, r, nxt, float(term))
        obs = env.reset(seed=1)[0] if term or trunc else nxt
    stats = agent.update(buf, rng)
    assert np.isfinite(stats["critic_loss"])

    path = tmp_path / "agent.pt"
    agent.save(str(path))
    loaded = SACAgent.load(str(path), device="cpu")
    with torch.no_grad():
        assert np.allclose(agent.act(obs), loaded.act(obs))
