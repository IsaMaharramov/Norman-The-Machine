from __future__ import annotations

import copy
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_STD_MIN, LOG_STD_MAX = -20.0, 2.0


@dataclass
class SACConfig:
    hidden: int = 128
    gamma: float = 0.99
    tau: float = 0.005
    lr: float = 3e-4
    batch_size: int = 256
    buffer_size: int = 1_000_000
    warmup_steps: int = 5_000
    updates_per_step: int = 1
    init_alpha: float = 0.2


def mlp(inp: int, out: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(inp, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, out),
    )


class Actor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int):
        super().__init__()
        self.net = mlp(obs_dim, 2 * act_dim, hidden)

    def forward(self, obs: torch.Tensor):
        mu, log_std = self.net(obs).chunk(2, dim=-1)
        return mu, log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)

    def sample(self, obs: torch.Tensor):
        mu, log_std = self(obs)
        dist = torch.distributions.Normal(mu, log_std.exp())
        raw = dist.rsample()
        action = torch.tanh(raw)
        log_prob = dist.log_prob(raw) - 2.0 * (np.log(2.0) - raw - F.softplus(-2.0 * raw))
        return action, log_prob.sum(-1, keepdim=True), torch.tanh(mu)


class TwinCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int):
        super().__init__()
        self.q1 = mlp(obs_dim + act_dim, 1, hidden)
        self.q2 = mlp(obs_dim + act_dim, 1, hidden)

    def forward(self, obs: torch.Tensor, act: torch.Tensor):
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x), self.q2(x)


class ReplayBuffer:
    fields = ("obs", "act", "rew", "next_obs", "done", "cost")

    def __init__(self, obs_dim: int, act_dim: int, capacity: int):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros((capacity, 1), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.done = np.zeros((capacity, 1), dtype=np.float32)
        self.cost = np.zeros((capacity, 1), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, obs, act, rew, next_obs, done, cost: float = 0.0) -> None:
        i = self.ptr
        self.obs[i], self.act[i], self.rew[i] = obs, act, rew
        self.next_obs[i], self.done[i], self.cost[i] = next_obs, done, cost
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch: int, rng: np.random.Generator):
        idx = rng.integers(0, self.size, size=batch)
        return (self.obs[idx], self.act[idx], self.rew[idx], self.next_obs[idx], self.done[idx],
                self.cost[idx])

    def __len__(self) -> int:
        return self.size

    def state_dict(self) -> dict:
        return {"ptr": self.ptr, "size": self.size, **{k: getattr(self, k)[:self.size] for k in self.fields}}

    def load_state_dict(self, state: dict) -> None:
        self.ptr, self.size = state["ptr"], state["size"]
        for k in self.fields:
            getattr(self, k)[:self.size] = state[k]


class SACAgent:
    name = "sac"
    config_class = SACConfig

    def __init__(self, obs_dim: int, act_dim: int, config: SACConfig | None = None, device: str | None = None):
        self.cfg = config or self.config_class()
        self.obs_dim, self.act_dim = obs_dim, act_dim
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        c = self.cfg
        self.actor = Actor(obs_dim, act_dim, c.hidden).to(self.device)
        self.critic = TwinCritic(obs_dim, act_dim, c.hidden).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self.log_alpha = torch.tensor(np.log(c.init_alpha), device=self.device, requires_grad=True)
        self.target_entropy = -float(act_dim)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=c.lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=c.lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=c.lr)
        self.deterministic = True
        self.extra = {}

    @property
    def alpha(self) -> float:
        return float(self.log_alpha.exp())

    def reset(self) -> None:
        pass

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool | None = None) -> np.ndarray:
        det = self.deterministic if deterministic is None else deterministic
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        if det:
            mu, _ = self.actor(o)
            return torch.tanh(mu).squeeze(0).cpu().numpy()
        action, _, _ = self.actor.sample(o)
        return action.squeeze(0).cpu().numpy()

    def _critics(self) -> list[nn.Module]:
        return [self.critic]

    def _targets(self) -> list[tuple[nn.Module, nn.Module]]:
        return [(self.critic, self.critic_target)]

    def _update_critics(self, o, a, r, c, o2, d, a2, logp2, alpha) -> dict:
        with torch.no_grad():
            q1_t, q2_t = self.critic_target(o2, a2)
            target = r + self.cfg.gamma * (1.0 - d) * (torch.min(q1_t, q2_t) - alpha * logp2)
        q1, q2 = self.critic(o, a)
        loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.critic_opt.zero_grad(set_to_none=True)
        loss.backward()
        self.critic_opt.step()
        return {"critic_loss": float(loss)}

    def _actor_loss(self, o, a_pi, logp, alpha) -> torch.Tensor:
        q1, q2 = self.critic(o, a_pi)
        return (alpha * logp - torch.min(q1, q2)).mean()

    def update(self, buffer: ReplayBuffer, rng: np.random.Generator) -> dict:
        batch = buffer.sample(self.cfg.batch_size, rng)
        o, a, r, o2, d, c = (torch.as_tensor(x, device=self.device) for x in batch)
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            a2, logp2, _ = self.actor.sample(o2)
        stats = self._update_critics(o, a, r, c, o2, d, a2, logp2, alpha)

        for net in self._critics():
            net.requires_grad_(False)
        a_pi, logp, _ = self.actor.sample(o)
        actor_loss = self._actor_loss(o, a_pi, logp, alpha)
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()
        for net in self._critics():
            net.requires_grad_(True)

        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()

        with torch.no_grad():
            for net, target in self._targets():
                for p, tp in zip(net.parameters(), target.parameters(), strict=True):
                    tp.mul_(1.0 - self.cfg.tau).add_(self.cfg.tau * p)

        stats.update({"actor_loss": float(actor_loss), "alpha": self.alpha, "entropy": float(-logp.mean())})
        return stats

    def _state(self) -> dict:
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "log_alpha": float(self.log_alpha),
        }

    def _load_state(self, ckpt: dict) -> None:
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic_target"])
        with torch.no_grad():
            self.log_alpha.fill_(ckpt["log_alpha"])

    def optimizers(self) -> dict[str, torch.optim.Optimizer]:
        return {"actor": self.actor_opt, "critic": self.critic_opt, "alpha": self.alpha_opt}

    def checkpoint(self, extra: dict | None = None) -> dict:
        return {
            "algo": self.name,
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "config": asdict(self.cfg),
            **self._state(),
            "extra": extra or {},
        }

    def save(self, path: str, extra: dict | None = None) -> None:
        torch.save(self.checkpoint(extra), path)

    def load_checkpoint(self, ckpt: dict) -> None:
        self._load_state(ckpt)
        self.extra = ckpt.get("extra", {})

    @classmethod
    def from_checkpoint(cls, ckpt: dict, device: str | None = None):
        agent = cls(ckpt["obs_dim"], ckpt["act_dim"], cls.config_class(**ckpt["config"]), device)
        agent.load_checkpoint(ckpt)
        return agent

    @classmethod
    def load(cls, path: str, device: str | None = None):
        return cls.from_checkpoint(torch.load(path, map_location="cpu", weights_only=False), device)
