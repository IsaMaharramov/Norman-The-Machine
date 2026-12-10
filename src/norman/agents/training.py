from __future__ import annotations

import csv
import os
import time
from pathlib import Path

import numpy as np

from norman.envs.load_follow import LoadFollowEnv
from norman.envs.scenarios import BENCHMARK_SCENARIOS
from norman.evaluation import CYCLES, run_episode

VALIDATION_SEED = 1000
RESUME_FILE = "resume.pt"


def validate(agent, core: str = "point", secondary: bool = False, seed: int = VALIDATION_SEED,
             hours: float = 24.0, cycles: tuple[str, ...] = CYCLES, design: str = "PWR") -> dict:
    rmse, cost, trips = [], [], 0
    for cycle in cycles:
        for scenario in BENCHMARK_SCENARIOS:
            env = LoadFollowEnv(scenario=scenario, cycle=cycle, core=core, secondary=secondary, hours=hours,
                                design=design)
            _, m = run_episode(env, agent, seed)
            rmse.append(m["rmse_pct"])
            cost.append(m["cost_steps"])
            trips += int(m["trip"])
    return {"eval_rmse_pct": float(np.mean(rmse)), "eval_cost_per_day": round(float(np.mean(cost)), 3),
            "eval_trips": trips}


def selection_score(row: dict) -> float:
    return row["eval_rmse_pct"] + 0.4 * row["eval_cost_per_day"] + 10.0 * row["eval_trips"]


def trip_terms(env) -> tuple[float, float]:
    remaining = env.steps - env.t + 1
    g = env.reward_gamma
    return (1.0 - g ** remaining) / (1.0 - g), float(remaining)


class Trainer:
    def __init__(self, env: LoadFollowEnv, agent, out: Path, fields: list[str], rng: np.random.Generator,
                 eval_every: int = 10, core: str = "point", secondary: bool = False, eval_hours: float = 24.0,
                 eval_cycles: tuple[str, ...] = CYCLES):
        self.env, self.agent, self.out, self.rng = env, agent, Path(out), rng
        self.fields = ["episode", "steps", "return", "cost", "budget_cost", "trip", "rmse_pct", "lagrange",
                       *fields, "eval_rmse_pct", "eval_cost_per_day", "eval_trips", "wall_s"]
        self.eval_every, self.core, self.secondary, self.eval_hours = eval_every, core, secondary, eval_hours
        self.eval_cycles = tuple(eval_cycles)
        self.best = float("inf")
        self.steps = 0
        self.start = time.perf_counter()
        self.loop_state = dict

    def reset_env(self):
        obs, _ = self.env.reset(seed=int(self.rng.integers(0, 2**31 - 1)))
        self.ep_return, self.ep_cost, self.ep_budget, self.errors = 0.0, 0.0, 0.0, []
        return obs

    def record(self, reward: float, info: dict, spent: float) -> None:
        self.ep_return += reward
        self.ep_cost += info["cost"]
        self.ep_budget += spent
        self.errors.append(info["error"])
        self.steps += 1

    def finish(self, episode: int, info: dict, stats: dict, writer, fh) -> None:
        row = {
            "episode": episode, "steps": self.steps, "return": round(self.ep_return, 3), "cost": self.ep_cost,
            "budget_cost": self.ep_budget, "trip": info.get("trip", False),
            "rmse_pct": round(float(np.sqrt(np.mean(np.square(self.errors))) * 100), 3),
            "lagrange": round(float(getattr(self.agent, "lagrange", 0.0)), 5),
        }
        for key in self.fields:
            if key in stats and key not in row:
                row[key] = round(float(stats[key]), 5)
        checkpoint = (episode + 1) % self.eval_every == 0
        if checkpoint:
            row.update(validate(self.agent, self.core, self.secondary, hours=self.eval_hours,
                                cycles=self.eval_cycles, design=self.env.design))
            self.agent.save(str(self.out / "last.pt"), extra={"episode": episode})
            score = selection_score(row)
            if score < self.best:
                self.best = score
                self.agent.save(str(self.out / "best.pt"), extra={"episode": episode, **row})
        row["wall_s"] = round(time.perf_counter() - self.start, 1)
        writer.writerow(row)
        fh.flush()
        if checkpoint:
            self.save_state(episode + 1)
        print(" | ".join(f"{k}={v}" for k, v in row.items()), flush=True)

    def save_state(self, episode: int) -> None:
        import torch

        state = {
            "episode": episode,
            "steps": self.steps,
            "best": self.best,
            "wall_s": time.perf_counter() - self.start,
            "rng": self.rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
            "action_rng": self.env.action_space.np_random.bit_generator.state,
            "agent": self.agent.checkpoint(),
            "optimizers": {name: opt.state_dict() for name, opt in self.agent.optimizers().items()},
            "loop": self.loop_state(),
        }
        tmp = self.out / f"{RESUME_FILE}.tmp"
        torch.save(state, tmp)
        os.replace(tmp, self.out / RESUME_FILE)

    def load_state(self) -> dict | None:
        import torch

        path = self.out / RESUME_FILE
        if not path.exists():
            print(f"no {RESUME_FILE} in {self.out}, starting from the first episode", flush=True)
            return None
        state = torch.load(path, map_location="cpu", weights_only=False)
        self.agent.load_checkpoint(state["agent"])
        for name, opt in self.agent.optimizers().items():
            opt.load_state_dict(state["optimizers"][name])
        self.steps, self.best = state["steps"], state["best"]
        self.start = time.perf_counter() - state["wall_s"]
        self.rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"])
        self.env.action_space.np_random.bit_generator.state = state["action_rng"]
        print(f"resuming {self.out} at episode {state['episode']}", flush=True)
        return state

    def open_log(self, first_episode: int = 0):
        path = self.out / "train_log.csv"
        kept = []
        if first_episode and path.exists():
            with path.open(newline="") as fh:
                kept = [row for row in csv.DictReader(fh) if row.get("wall_s") and int(row["episode"]) < first_episode]
        fh = path.open("w", newline="")
        writer = csv.DictWriter(fh, fieldnames=self.fields)
        writer.writeheader()
        writer.writerows(kept)
        return fh, writer


def train_off_policy(env: LoadFollowEnv, agent, out: Path, episodes: int, rng: np.random.Generator,
                     eval_every: int = 10, core: str = "point", secondary: bool = False,
                     eval_hours: float = 24.0, resume: bool = False,
                     eval_cycles: tuple[str, ...] = CYCLES) -> None:
    from norman.agents.sac import ReplayBuffer

    cfg = agent.cfg
    buffer = ReplayBuffer(agent.obs_dim, agent.act_dim, cfg.buffer_size)
    constrained = hasattr(agent, "update_multiplier")
    trainer = Trainer(env, agent, out, ["alpha", "critic_loss", "cost_q"], rng, eval_every, core, secondary,
                      eval_hours, eval_cycles)
    trainer.loop_state = lambda: {"buffer": buffer.state_dict()}
    state = trainer.load_state() if resume else None
    if state:
        buffer.load_state_dict(state["loop"]["buffer"])
    first = state["episode"] if state else 0
    fh, writer = trainer.open_log(first)
    with fh:
        for ep in range(first, episodes):
            obs = trainer.reset_env()
            done, stats, info = False, {}, {}
            while not done:
                if trainer.steps < cfg.warmup_steps:
                    action = env.action_space.sample()
                else:
                    action = agent.act(obs, deterministic=False)
                next_obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                cost = spent = info["cost"]
                if info["trip"]:
                    cost, spent = trip_terms(env)
                buffer.add(obs, action, reward, next_obs, float(terminated), cost)
                obs = next_obs
                trainer.record(reward, info, spent)
                if trainer.steps >= cfg.warmup_steps:
                    for _ in range(cfg.updates_per_step):
                        stats = agent.update(buffer, rng)
            if constrained and trainer.steps >= cfg.warmup_steps:
                agent.update_multiplier(trainer.ep_budget)
            stats.setdefault("alpha", agent.alpha)
            trainer.finish(ep, info, stats, writer, fh)


def train_on_policy(env: LoadFollowEnv, agent, out: Path, episodes: int, rng: np.random.Generator,
                    eval_every: int = 50, core: str = "point", secondary: bool = False,
                    eval_hours: float = 24.0, resume: bool = False,
                    eval_cycles: tuple[str, ...] = CYCLES) -> None:
    from norman.agents.ppo import RolloutBuffer

    cfg = agent.cfg
    buf = RolloutBuffer(agent.obs_dim, agent.act_dim, cfg.rollout_steps)
    trainer = Trainer(env, agent, out, ["policy_loss", "value_loss", "approx_kl", "clip_frac", "std"], rng,
                      eval_every, core, secondary, eval_hours, eval_cycles)
    budgets, stats, episode = [], {}, 0
    trainer.loop_state = lambda: {"buffer": buf.state_dict(), "budgets": list(budgets), "stats": dict(stats)}
    state = trainer.load_state() if resume else None
    if state:
        buf.load_state_dict(state["loop"]["buffer"])
        budgets, stats, episode = state["loop"]["budgets"], state["loop"]["stats"], state["episode"]
    fh, writer = trainer.open_log(episode)
    with fh:
        obs = trainer.reset_env()
        while episode < episodes:
            while not buf.full:
                raw, logp, v, vc = agent.explore(obs, rng)
                next_obs, reward, terminated, truncated, info = env.step(np.clip(raw, -1.0, 1.0))
                cost = spent = info["cost"]
                if info["trip"]:
                    cost, spent = trip_terms(env)
                learn_reward, learn_cost = reward, cost
                if truncated and not terminated:
                    bv, bvc = agent.values(next_obs)
                    learn_reward += cfg.gamma * bv
                    learn_cost += cfg.cost_gamma * bvc
                done = terminated or truncated
                buf.add(obs, raw, logp, learn_reward, learn_cost, v, vc, float(done))
                trainer.record(reward, info, spent)
                if done:
                    budgets.append(trainer.ep_budget)
                    trainer.finish(episode, info, stats, writer, fh)
                    episode += 1
                    if episode >= episodes:
                        break
                    obs = trainer.reset_env()
                else:
                    obs = next_obs
            if episode >= episodes:
                break
            last_v, last_vc = agent.values(obs)
            if budgets:
                agent.update_multiplier(float(np.mean(budgets)))
            stats = agent.update(buf, last_v, last_vc)
            buf.clear()
            budgets = []
