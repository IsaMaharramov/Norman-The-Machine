import importlib.util

import numpy as np
import pytest

from norman.agents.lagrangian import LagrangeMultiplier
from norman.envs.load_follow import LoadFollowEnv

needs_torch = pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch not installed")


def test_multiplier_rises_while_over_budget_and_relaxes():
    m = LagrangeMultiplier(cost_limit=5.0, lr=0.02)
    values = [m.update(25.0) for _ in range(10)]
    assert values == sorted(values)
    assert values[-1] == pytest.approx(0.2, rel=1e-3)
    for _ in range(200):
        m.update(0.0)
    assert m.value == 0.0


def test_multiplier_step_does_not_depend_on_violation_size():
    small, large = LagrangeMultiplier(5.0), LagrangeMultiplier(5.0)
    for _ in range(10):
        small.update(6.0)
        large.update(1440.0)
    assert small.value == pytest.approx(large.value, rel=1e-3)
    capped = LagrangeMultiplier(5.0, lr=1.0, max_value=3.0)
    for _ in range(10):
        capped.update(100.0)
    assert capped.value == 3.0
    assert LagrangeMultiplier(5.0).update(0.0) == 0.0


@needs_torch
def test_gae_stops_at_episode_ends():
    from norman.agents.ppo import gae

    rew = np.array([1.0, 1.0, 1.0])
    val = np.zeros(3)
    done = np.array([0.0, 1.0, 0.0])
    adv, ret = gae(rew, val, done, last_val=10.0, gamma=0.5, lam=1.0)
    assert adv[2] == pytest.approx(6.0)
    assert adv[1] == pytest.approx(1.0)
    assert adv[0] == pytest.approx(1.5)
    np.testing.assert_allclose(ret, adv)


def _env():
    return LoadFollowEnv(scenario="eur_daily", cycle="MOC", hours=1.0)


@needs_torch
def test_sac_lagrangian_learns_costs_and_roundtrips(tmp_path):
    from norman.agents import load_agent
    from norman.agents.sac import ReplayBuffer
    from norman.agents.sac_lagrangian import SACLagConfig, SACLagrangianAgent

    env = _env()
    obs, _ = env.reset(seed=0)
    agent = SACLagrangianAgent(env.observation_space.shape[0], 2, SACLagConfig(batch_size=8, hidden=32), "cpu")
    buf = ReplayBuffer(env.observation_space.shape[0], 2, 100)
    for i in range(16):
        action = np.array([0.1 * np.sin(i), 0.0], dtype=np.float32)
        nxt, r, term, trunc, _ = env.step(action)
        buf.add(obs, action, r, nxt, float(term), 1.0)
        obs = env.reset(seed=1)[0] if term or trunc else nxt
    rng = np.random.default_rng(0)
    first = agent.update(buf, rng)
    for _ in range(30):
        stats = agent.update(buf, rng)
    assert stats["cost_q"] > first["cost_q"]
    agent.update_multiplier(50.0)
    assert agent.lagrange > 0.0

    path = tmp_path / "sac_lag.pt"
    agent.save(str(path))
    loaded = load_agent(str(path), device="cpu")
    assert isinstance(loaded, SACLagrangianAgent)
    assert loaded.lagrange == pytest.approx(agent.lagrange)
    np.testing.assert_allclose(loaded.act(obs), agent.act(obs), atol=1e-6)


@needs_torch
def test_ppo_lagrangian_updates_and_roundtrips(tmp_path):
    from norman.agents import load_agent
    from norman.agents.ppo import PPOAgent, PPOConfig, RolloutBuffer

    env = _env()
    obs, _ = env.reset(seed=0)
    cfg = PPOConfig(hidden=32, rollout_steps=32, minibatch_size=8, epochs=2, lagrangian=True)
    agent = PPOAgent(env.observation_space.shape[0], 2, cfg)
    buf = RolloutBuffer(env.observation_space.shape[0], 2, cfg.rollout_steps)
    rng = np.random.default_rng(0)
    while not buf.full:
        raw, logp, v, vc = agent.explore(obs, rng)
        nxt, r, term, trunc, info = env.step(np.clip(raw, -1.0, 1.0))
        buf.add(obs, raw, logp, r, info["cost"], v, vc, float(term or trunc))
        obs = env.reset(seed=1)[0] if term or trunc else nxt
    agent.update_multiplier(40.0)
    stats = agent.update(buf, *agent.values(obs))
    assert stats["updates"] > 0
    assert stats["lagrange"] > 0.0
    assert np.isfinite(stats["value_loss"])
    assert np.all(np.abs(agent.act(obs)) <= 1.0)

    path = tmp_path / "ppo_lag.pt"
    agent.save(str(path))
    loaded = load_agent(str(path))
    assert loaded.name == "ppo-lag"
    np.testing.assert_allclose(loaded.act(obs), agent.act(obs), atol=1e-6)


@needs_torch
def test_ppo_rollout_path_matches_the_torch_networks():
    import torch

    from norman.agents.ppo import PPOAgent, PPOConfig, RolloutBuffer

    agent = PPOAgent(14, 2, PPOConfig(hidden=32, rollout_steps=16, minibatch_size=8, epochs=1))
    rng = np.random.default_rng(3)
    buf = RolloutBuffer(14, 2, 16)
    for _ in range(16):
        obs = rng.normal(size=14).astype(np.float32)
        buf.add(obs, rng.normal(size=2), -1.0, -1.0, 0.0, 0.0, 0.0, 0.0)
    agent.update(buf, 0.0, 0.0)
    obs = rng.normal(size=14).astype(np.float32)
    raw, logp, v, vc = agent.explore(obs, rng)
    o = torch.as_tensor(obs).unsqueeze(0)
    with torch.no_grad():
        expected = agent.policy.dist(o).log_prob(torch.as_tensor(raw).unsqueeze(0)).sum()
        assert logp == pytest.approx(float(expected), abs=1e-4)
        assert v == pytest.approx(float(agent.value(o)), abs=1e-5)
        assert vc == pytest.approx(float(agent.cost_value(o)), abs=1e-5)
    np.testing.assert_allclose(agent.values(obs), (v, vc))


@needs_torch
def test_harness_loads_checkpoints_by_algorithm(tmp_path):
    from norman.agents.ppo import PPOAgent, PPOConfig
    from norman.evaluation import make_controller

    path = tmp_path / "ppo.pt"
    PPOAgent(14, 2, PPOConfig(hidden=16)).save(str(path))
    assert make_controller("ppo", str(path)).name == "ppo"
    with pytest.raises(SystemExit):
        make_controller("sac", str(path))
    with pytest.raises(SystemExit):
        make_controller("ppo-lag")


@needs_torch
@pytest.mark.parametrize("algo", ["sac", "sac-lag", "ppo", "ppo-lag"])
def test_training_writes_log_and_checkpoints(tmp_path, algo):
    from norman.__main__ import main
    from norman.agents import load_agent

    out = tmp_path / algo
    main(["train", "--algo", algo, "--episodes", "2", "--hours", "0.25", "--eval-every", "1",
          "--eval-hours", "0.1", "--warmup-steps", "10", "--batch-size", "8", "--rollout-steps", "12",
          "--device", "cpu", "--out", str(out)])
    lines = (out / "train_log.csv").read_text().strip().splitlines()
    assert len(lines) >= 3
    assert (out / "best.pt").exists()
    assert load_agent(str(out / "best.pt")).name == algo


def _log_without_wall_time(path):
    import csv

    with (path / "train_log.csv").open(newline="") as fh:
        return [{k: v for k, v in row.items() if k != "wall_s"} for row in csv.DictReader(fh)]


def _assert_same_checkpoint(a, b):
    import torch

    assert a.keys() == b.keys()
    for key in a:
        if isinstance(a[key], dict):
            _assert_same_checkpoint(a[key], b[key])
        elif isinstance(a[key], torch.Tensor):
            assert torch.equal(a[key], b[key]), key
        else:
            assert a[key] == b[key], key


@needs_torch
@pytest.mark.parametrize("algo", ["sac", "sac-lag", "ppo", "ppo-lag"])
def test_resumed_training_matches_an_uninterrupted_run(tmp_path, algo):
    import torch

    from norman.__main__ import main

    common = ["train", "--algo", algo, "--hours", "0.25", "--eval-every", "2", "--eval-hours", "0.1",
              "--warmup-steps", "10", "--batch-size", "8", "--rollout-steps", "12", "--hidden", "16",
              "--device", "cpu"]
    straight, split = tmp_path / "straight", tmp_path / "split"
    main([*common, "--episodes", "4", "--out", str(straight)])
    main([*common, "--episodes", "3", "--out", str(split)])
    assert len(_log_without_wall_time(split)) == 3
    main(["train", "--resume", str(split), "--episodes", "4"])

    assert _log_without_wall_time(split) == _log_without_wall_time(straight)
    _assert_same_checkpoint(torch.load(straight / "last.pt", weights_only=False),
                            torch.load(split / "last.pt", weights_only=False))
    state = torch.load(split / "resume.pt", weights_only=False)
    assert state["episode"] == 4


@needs_torch
@pytest.mark.parametrize("algo", ["sac", "sac-lag", "ppo", "ppo-lag"])
def test_validation_does_not_change_training(tmp_path, algo):
    from norman.__main__ import main

    common = ["train", "--algo", algo, "--episodes", "3", "--hours", "0.25", "--eval-hours", "0.1",
              "--warmup-steps", "1", "--batch-size", "8", "--rollout-steps", "12", "--hidden", "16",
              "--device", "cpu"]
    logs = []
    for every in (1, 3):
        out = tmp_path / f"every_{every}"
        main([*common, "--eval-every", str(every), "--out", str(out)])
        logs.append([{k: v for k, v in row.items() if not k.startswith("eval_")}
                     for row in _log_without_wall_time(out)])
    assert logs[0] == logs[1]


@needs_torch
def test_training_validates_on_the_chosen_cycle_states(tmp_path, monkeypatch):
    import json

    from norman.__main__ import main
    from norman.agents import training

    seen = []
    real = training.validate

    def spy(*args, **kwargs):
        seen.append(kwargs["cycles"])
        return real(*args, **kwargs)

    monkeypatch.setattr(training, "validate", spy)
    out = tmp_path / "moc"
    main(["train", "--algo", "ppo", "--episodes", "2", "--hours", "0.25", "--eval-every", "1",
          "--eval-hours", "0.1", "--rollout-steps", "12", "--hidden", "16", "--eval-cycles", "MOC",
          "--out", str(out)])
    assert seen == [("MOC",), ("MOC",)]
    assert json.loads((out / "config.json").read_text())["eval_cycles"] == ["MOC"]


@needs_torch
def test_training_on_the_smr_validates_on_the_smr(tmp_path, monkeypatch):
    import json

    from norman.__main__ import main
    from norman.agents import training

    seen = []
    real = training.validate

    def spy(*args, **kwargs):
        seen.append(kwargs["design"])
        return real(*args, **kwargs)

    monkeypatch.setattr(training, "validate", spy)
    out = tmp_path / "smr"
    main(["train", "--algo", "ppo", "--design", "SMR", "--episodes", "2", "--hours", "0.25", "--eval-every", "1",
          "--eval-hours", "0.1", "--rollout-steps", "12", "--hidden", "16", "--eval-cycles", "MOC",
          "--out", str(out)])
    assert seen == ["SMR", "SMR"]
    assert json.loads((out / "config.json").read_text())["design"] == "SMR"
    with pytest.raises(SystemExit):
        main(["train", "--design", "SMR", "--core", "axial", "--out", str(tmp_path / "axial")])


@needs_torch
def test_resume_needs_a_saved_run(tmp_path):
    from norman.__main__ import main

    with pytest.raises(SystemExit):
        main(["train", "--resume", str(tmp_path / "missing")])
