from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from norman.agents.lagrangian import LagrangeMultiplier
from norman.agents.sac import mlp


@dataclass
class PPOConfig:
    hidden: int = 128
    gamma: float = 0.99
    gae_lambda: float = 0.95
    lr: float = 3e-4
    rollout_steps: int = 5760
    epochs: int = 10
    minibatch_size: int = 512
    clip: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.0
    max_grad_norm: float = 0.5
    target_kl: float = 0.02
    init_log_std: float = -1.0
    lagrangian: bool = False
    cost_limit: float = 5.0
    cost_gamma: float = 0.99
    lagrangian_lr: float = 0.02


class GaussianPolicy(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int, init_log_std: float):
        super().__init__()
        self.mean = mlp(obs_dim, act_dim, hidden)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(init_log_std)))

    def dist(self, obs: torch.Tensor) -> torch.distributions.Normal:
        return torch.distributions.Normal(self.mean(obs), self.log_std.exp())


class RolloutBuffer:
    fields = ("obs", "act", "logp", "rew", "cost", "val", "cval", "done")

    def __init__(self, obs_dim: int, act_dim: int, size: int):
        self.size = size
        self.obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.act = np.zeros((size, act_dim), dtype=np.float32)
        self.logp = np.zeros(size, dtype=np.float32)
        self.rew = np.zeros(size, dtype=np.float32)
        self.cost = np.zeros(size, dtype=np.float32)
        self.val = np.zeros(size, dtype=np.float32)
        self.cval = np.zeros(size, dtype=np.float32)
        self.done = np.zeros(size, dtype=np.float32)
        self.ptr = 0

    def add(self, obs, act, logp, rew, cost, val, cval, done) -> None:
        i = self.ptr
        self.obs[i], self.act[i], self.logp[i] = obs, act, logp
        self.rew[i], self.cost[i] = rew, cost
        self.val[i], self.cval[i], self.done[i] = val, cval, done
        self.ptr += 1

    @property
    def full(self) -> bool:
        return self.ptr >= self.size

    def clear(self) -> None:
        self.ptr = 0

    def state_dict(self) -> dict:
        return {"ptr": self.ptr, **{k: getattr(self, k)[:self.ptr] for k in self.fields}}

    def load_state_dict(self, state: dict) -> None:
        self.ptr = state["ptr"]
        for k in self.fields:
            getattr(self, k)[:self.ptr] = state[k]


def gae(rew: np.ndarray, val: np.ndarray, done: np.ndarray, last_val: float, gamma: float, lam: float):
    n = len(rew)
    adv = np.zeros(n, dtype=np.float64)
    running = 0.0
    for t in range(n - 1, -1, -1):
        next_val = last_val if t == n - 1 else val[t + 1]
        live = 1.0 - done[t]
        delta = rew[t] + gamma * next_val * live - val[t]
        running = delta + gamma * lam * live * running
        adv[t] = running
    return adv, adv + val


def numpy_layers(net: nn.Sequential) -> list[tuple[np.ndarray, np.ndarray]]:
    return [(m.weight.detach().cpu().numpy().T.astype(np.float64), m.bias.detach().cpu().numpy().astype(np.float64))
            for m in net if isinstance(m, nn.Linear)]


def numpy_forward(layers: list[tuple[np.ndarray, np.ndarray]], x: np.ndarray) -> np.ndarray:
    for i, (w, b) in enumerate(layers):
        x = x @ w + b
        if i < len(layers) - 1:
            x = np.maximum(x, 0.0)
    return x


class PPOAgent:
    config_class = PPOConfig

    def __init__(self, obs_dim: int, act_dim: int, config: PPOConfig | None = None, device: str | None = None):
        self.cfg = config or PPOConfig()
        self.obs_dim, self.act_dim = obs_dim, act_dim
        self.device = torch.device(device or "cpu")
        c = self.cfg
        self.policy = GaussianPolicy(obs_dim, act_dim, c.hidden, c.init_log_std).to(self.device)
        self.value = mlp(obs_dim, 1, c.hidden).to(self.device)
        self.cost_value = mlp(obs_dim, 1, c.hidden).to(self.device)
        self.policy_opt = torch.optim.Adam(self.policy.parameters(), lr=c.lr)
        self.value_params = list(self.value.parameters()) + list(self.cost_value.parameters())
        self.value_opt = torch.optim.Adam(self.value_params, lr=c.lr)
        self.multiplier = LagrangeMultiplier(c.cost_limit, c.lagrangian_lr)
        self.deterministic = True
        self.extra = {}
        self.sync_rollout_weights()

    def sync_rollout_weights(self) -> None:
        self._mean = numpy_layers(self.policy.mean)
        self._value = numpy_layers(self.value)
        self._cost = numpy_layers(self.cost_value)
        self._log_std = self.policy.log_std.detach().cpu().numpy().astype(np.float64)
        self._std = np.exp(self._log_std)

    @property
    def name(self) -> str:
        return "ppo-lag" if self.cfg.lagrangian else "ppo"

    @property
    def lagrange(self) -> float:
        return self.multiplier.value if self.cfg.lagrangian else 0.0

    def reset(self) -> None:
        pass

    def _tensor(self, obs) -> torch.Tensor:
        return torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool | None = None) -> np.ndarray:
        det = self.deterministic if deterministic is None else deterministic
        o = self._tensor(obs)
        a = self.policy.mean(o) if det else self.policy.dist(o).sample()
        return a.clamp(-1.0, 1.0).squeeze(0).cpu().numpy()

    def explore(self, obs: np.ndarray, rng: np.random.Generator):
        o = np.asarray(obs, dtype=np.float64)
        mean = numpy_forward(self._mean, o)
        noise = rng.standard_normal(mean.shape)
        raw = mean + self._std * noise
        logp = float(np.sum(-0.5 * noise**2 - self._log_std - 0.5 * np.log(2.0 * np.pi)))
        return (raw.astype(np.float32), logp, float(numpy_forward(self._value, o)[0]),
                float(numpy_forward(self._cost, o)[0]))

    def values(self, obs: np.ndarray) -> tuple[float, float]:
        o = np.asarray(obs, dtype=np.float64)
        return float(numpy_forward(self._value, o)[0]), float(numpy_forward(self._cost, o)[0])

    def update_multiplier(self, episode_cost: float) -> float:
        return self.multiplier.update(episode_cost) if self.cfg.lagrangian else 0.0

    def update(self, buf: RolloutBuffer, last_val: float, last_cval: float) -> dict:
        c = self.cfg
        n = buf.ptr
        adv, ret = gae(buf.rew[:n], buf.val[:n], buf.done[:n], last_val, c.gamma, c.gae_lambda)
        cadv, cret = gae(buf.cost[:n], buf.cval[:n], buf.done[:n], last_cval, c.cost_gamma, c.gae_lambda)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        cadv = cadv - cadv.mean()
        lam = self.lagrange
        combined = (adv - lam * cadv) / (1.0 + lam)

        t = lambda x: torch.as_tensor(np.asarray(x, dtype=np.float32), device=self.device)
        obs, act, old_logp = t(buf.obs[:n]), t(buf.act[:n]), t(buf.logp[:n])
        a_t, ret_t, cret_t = t(combined), t(ret), t(cret)

        stats = {"policy_loss": 0.0, "value_loss": 0.0, "approx_kl": 0.0, "clip_frac": 0.0}
        updates = 0
        stop = False
        for _ in range(c.epochs):
            perm = torch.randperm(n, device=self.device)
            for start in range(0, n, c.minibatch_size):
                idx = perm[start:start + c.minibatch_size]
                dist = self.policy.dist(obs[idx])
                logp = dist.log_prob(act[idx]).sum(-1)
                log_ratio = logp - old_logp[idx]
                ratio = log_ratio.exp()
                surrogate = torch.min(ratio * a_t[idx], ratio.clamp(1.0 - c.clip, 1.0 + c.clip) * a_t[idx])
                policy_loss = -surrogate.mean() - c.entropy_coef * dist.entropy().sum(-1).mean()
                self.policy_opt.zero_grad(set_to_none=True)
                policy_loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), c.max_grad_norm)
                self.policy_opt.step()

                value_loss = c.value_coef * (
                    F.mse_loss(self.value(obs[idx]).squeeze(-1), ret_t[idx])
                    + F.mse_loss(self.cost_value(obs[idx]).squeeze(-1), cret_t[idx])
                )
                self.value_opt.zero_grad(set_to_none=True)
                value_loss.backward()
                nn.utils.clip_grad_norm_(self.value_params, c.max_grad_norm)
                self.value_opt.step()

                with torch.no_grad():
                    kl = float(((ratio - 1.0) - log_ratio).mean())
                    stats["policy_loss"] += float(policy_loss)
                    stats["value_loss"] += float(value_loss)
                    stats["approx_kl"] += kl
                    stats["clip_frac"] += float(((ratio - 1.0).abs() > c.clip).float().mean())
                updates += 1
                if kl > 1.5 * c.target_kl:
                    stop = True
                    break
            if stop:
                break
        self.sync_rollout_weights()
        stats = {k: v / max(updates, 1) for k, v in stats.items()}
        stats.update({"updates": updates, "std": float(self.policy.log_std.exp().mean()), "lagrange": lam})
        return stats

    def optimizers(self) -> dict[str, torch.optim.Optimizer]:
        return {"policy": self.policy_opt, "value": self.value_opt}

    def checkpoint(self, extra: dict | None = None) -> dict:
        return {
            "algo": self.name,
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "config": asdict(self.cfg),
            "policy": self.policy.state_dict(),
            "value": self.value.state_dict(),
            "cost_value": self.cost_value.state_dict(),
            "multiplier": self.multiplier.state_dict(),
            "extra": extra or {},
        }

    def save(self, path: str, extra: dict | None = None) -> None:
        torch.save(self.checkpoint(extra), path)

    def load_checkpoint(self, ckpt: dict) -> None:
        self.policy.load_state_dict(ckpt["policy"])
        self.value.load_state_dict(ckpt["value"])
        self.cost_value.load_state_dict(ckpt["cost_value"])
        self.multiplier.load_state_dict(ckpt["multiplier"])
        self.sync_rollout_weights()
        self.extra = ckpt.get("extra", {})

    @classmethod
    def from_checkpoint(cls, ckpt: dict, device: str | None = None) -> PPOAgent:
        agent = cls(ckpt["obs_dim"], ckpt["act_dim"], PPOConfig(**ckpt["config"]), device)
        agent.load_checkpoint(ckpt)
        return agent

    @classmethod
    def load(cls, path: str, device: str | None = None) -> PPOAgent:
        return cls.from_checkpoint(torch.load(path, map_location="cpu", weights_only=False), device)
