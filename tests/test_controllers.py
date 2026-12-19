import numpy as np
import pytest

from norman.control.caoc import CAOCConfig, CAOCController
from norman.control.pid import PIDController
from norman.control.shield import FAST_LIMITS, MODEL_COEFFICIENTS, SafetyShield
from norman.envs.load_follow import AXIAL_OBS, AXIAL_OBS_NAMES, OBS, OBS_NAMES, LoadFollowEnv
from norman.evaluation import run_episode


@pytest.mark.parametrize("cycle", ["BOC", "MOC", "EOC"])
def test_pid_follows_the_eur_daily_cycle(cycle):
    env = LoadFollowEnv(scenario="eur_daily", cycle=cycle)
    _, m = run_episode(env, PIDController(), seed=0)
    assert not m["trip"]
    assert m["cost_steps"] == 0
    assert m["rmse_pct"] < 0.5


def axial_observation(delta_i_error, rod, axial_offset=0.0):
    obs = np.zeros(len(OBS_NAMES) + len(AXIAL_OBS_NAMES), dtype=np.float32)
    for name in ("power", "target_next", "target_15min"):
        obs[OBS[name]] = 1.0
    obs[OBS["rod_insertion"]] = rod
    obs[AXIAL_OBS["delta_i_error_band"]] = delta_i_error
    obs[AXIAL_OBS["axial_offset_10pct"]] = 10.0 * axial_offset
    return obs


def test_caoc_moves_the_bank_toward_the_axial_offset_target():
    controller = CAOCController()
    controller.reset()
    assert controller.act(axial_observation(0.4, 0.25))[1] == 0.0
    assert controller.act(axial_observation(1.0, 0.25))[1] > 0.0
    assert controller.act(axial_observation(-1.0, 0.25))[1] < 0.0
    deeper = controller.bank_reference(axial_observation(1.0, 0.25))
    assert deeper == pytest.approx(0.4)
    assert controller.act(axial_observation(1.0, deeper))[1] == 0.0


def test_caoc_rod_worth_reduces_to_the_s_curve_without_axial_offset():
    controller = CAOCController(CAOCConfig(extrapolation_fraction=0.0))
    for rod in (0.02, 0.1, 0.25, 0.5, 0.8):
        obs = axial_observation(0.0, rod)
        assert controller.differential_worth(obs) == pytest.approx(PIDController().differential_worth(obs))


@pytest.mark.parametrize("design", ["PWR", "SMR"])
def test_caoc_follows_the_rod_worth_on_the_fast_ramp(design):
    env = LoadFollowEnv(scenario="fast_ramp", cycle="EOC", core="axial", design=design, hours=8.0)
    caoc, pid = CAOCController(), PIDController()
    obs, _ = env.reset(seed=0)
    estimate, s_curve = [], []
    done = False
    while not done:
        table = np.array(env.reactor.rod_worth_table)
        depth = np.linspace(0.0, 1.0, len(table))
        slopes = 1e5 * np.abs(np.diff(table) / np.diff(depth))
        worth = np.interp(env.reactor.rod, (depth[1:] + depth[:-1]) / 2, slopes)
        estimate.append(worth / caoc.differential_worth(obs))
        s_curve.append(worth / pid.differential_worth(obs))
        obs, _, terminated, truncated, _ = env.step(caoc.act(obs))
        done = terminated or truncated
    assert max(estimate) < 2.5
    assert max(s_curve) > 3.5
    assert max(abs(h["power"] - h["target"]) for h in env.history) < 0.08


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


def test_shield_stops_the_overshoot_of_the_pid_on_the_axial_core():
    env = LoadFollowEnv(scenario="fast_ramp", cycle="MOC", core="axial", hours=7.0)
    _, plain = run_episode(env, PIDController(), seed=0)
    _, shielded = run_episode(SafetyShield(env), PIDController(), seed=0)
    assert plain["viol_ramp_rate"] > 0
    assert plain["max_abs_error_pct"] > 30
    assert shielded["viol_ramp_rate"] == 0
    assert shielded["viol_overpower"] == 0
    assert shielded["max_abs_error_pct"] < 7


def test_shield_applies_the_largest_safe_tenth_of_an_action():
    env = SafetyShield(LoadFollowEnv(hours=1.0))
    env.reset(seed=0)
    proposed = np.array([0.1, 0.0], dtype=np.float32)
    chosen, intervened = env.choose(proposed, np.zeros(2))
    tenths = round(float(10 * chosen[0] / proposed[0]))
    assert intervened
    assert 5 < tenths < 10
    assert not any(env.severity(env.unwrapped.peek(chosen)))
    assert any(env.severity(env.unwrapped.peek(proposed * ((tenths + 1) / 10))))


def test_shield_keeps_power_when_every_option_breaks_a_limit():
    env = LoadFollowEnv(scenario="fast_ramp", cycle="random", design="SMR", hours=7.0)
    _, plain = run_episode(env, PIDController(), seed=3001)
    _, shielded = run_episode(SafetyShield(env), PIDController(), seed=3001)
    assert plain["viol_ramp_rate"] > 0
    assert shielded["viol_ramp_rate"] == 0
    assert shielded["viol_overpower"] <= 1
    assert max(h["peak_power"] for h in env.history) < 1.051


def test_shield_keeps_its_margin():
    proposed = np.array([0.1, 0.0], dtype=np.float32)
    chosen = {}
    for margin in (0.0, 0.01):
        env = SafetyShield(LoadFollowEnv(hours=1.0), margin=margin)
        env.reset(seed=0)
        chosen[margin], _ = env.choose(proposed, np.zeros(2))
        prediction = env.unwrapped.peek(chosen[margin])
        assert prediction["peak_power"] <= 1.05 - margin
        assert abs(prediction["power"] - 1.0) <= 0.05 - margin
    assert 0.0 < chosen[0.01][0] < chosen[0.0][0]


def test_shield_gives_up_its_margin_before_a_limit():
    env = SafetyShield(LoadFollowEnv(hours=1.0), margin=0.06)
    env.reset(seed=0)
    chosen, intervened = env.choose(np.array([0.1, 0.0], dtype=np.float32), np.zeros(2))
    trip, broken, inside_margin = env.severity(env.unwrapped.peek(chosen, margin=env.margin))
    assert intervened
    assert not trip
    assert broken == 0
    assert inside_margin > 0


def test_shield_draws_its_model_from_the_episode_seed():
    env = SafetyShield(LoadFollowEnv(hours=0.5), model_error=0.1)
    drawn = []
    for seed in (0, 1, 0):
        env.reset(seed=seed)
        plant, model = env.unwrapped.reactor.params, env.model.params
        drawn.append(tuple(getattr(model, name) / getattr(plant, name) - 1.0 for name in MODEL_COEFFICIENTS))
        assert model.replace(**{name: getattr(plant, name) for name in MODEL_COEFFICIENTS}) == plant
    assert drawn[0] == drawn[2] != drawn[1]
    assert 0.0 < max(abs(error) for errors in drawn for error in errors) <= 0.1


@pytest.mark.parametrize("options", [{}, {"secondary": True}, {"core": "axial"}, {"core": "axial", "design": "SMR"}])
def test_shield_model_starts_every_minute_from_the_plant(options):
    env = SafetyShield(LoadFollowEnv(hours=0.5, **options), model_error=0.1)
    env.reset(seed=0)
    plant = env.unwrapped
    for rods in (0.05, -0.2, -0.2, 0.1, 0.1):
        action, before = np.array([rods, rods], dtype=np.float32), plant.reactor.power
        env.model.follow(plant.reactor)
        predicted = plant.peek(action, env.model)["power"]
        plant.step(action)
        change = plant.reactor.power - before
        assert 0.0 < abs(predicted - plant.reactor.power) < 0.25 * abs(change)


def test_shield_leaves_the_axial_offset_to_the_controller():
    env = LoadFollowEnv(scenario="fast_ramp", cycle="MOC", core="axial", hours=7.0)
    _, m = run_episode(SafetyShield(env), CAOCController(), seed=0)
    assert m["viol_axial_offset"] > 0
    assert m["viol_ramp_rate"] == 0
    assert m["max_abs_error_pct"] < 8
    _, strict = run_episode(SafetyShield(env, protected=(*FAST_LIMITS, "axial_offset")), CAOCController(), seed=0)
    assert strict["max_abs_error_pct"] > 30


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
