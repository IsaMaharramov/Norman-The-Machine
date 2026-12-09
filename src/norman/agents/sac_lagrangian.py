from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from norman.agents.lagrangian import LagrangeMultiplier
from norman.agents.sac import SACAgent, SACConfig, mlp


@dataclass
class SACLagConfig(SACConfig):
    cost_limit: float = 5.0
    cost_gamma: float = 0.99
    lagrangian_lr: float = 0.02


class SACLagrangianAgent(SACAgent):
    name = "sac-lag"
    config_class = SACLagConfig

    def __init__(self, obs_dim: int, act_dim: int, config: SACLagConfig | None = None, device: str | None = None):
        super().__init__(obs_dim, act_dim, config, device)
        c = self.cfg
        self.cost_critic = mlp(obs_dim + act_dim, 1, c.hidden).to(self.device)
        self.cost_critic_target = copy.deepcopy(self.cost_critic).requires_grad_(False)
        self.cost_opt = torch.optim.Adam(self.cost_critic.parameters(), lr=c.lr)
        self.multiplier = LagrangeMultiplier(c.cost_limit, c.lagrangian_lr)

    @property
    def lagrange(self) -> float:
        return self.multiplier.value

    def update_multiplier(self, episode_cost: float) -> float:
        return self.multiplier.update(episode_cost)

    def _critics(self) -> list[nn.Module]:
        return [self.critic, self.cost_critic]

    def _targets(self) -> list[tuple[nn.Module, nn.Module]]:
        return [(self.critic, self.critic_target), (self.cost_critic, self.cost_critic_target)]

    def _update_critics(self, o, a, r, c, o2, d, a2, logp2, alpha) -> dict:
        stats = super()._update_critics(o, a, r, c, o2, d, a2, logp2, alpha)
        with torch.no_grad():
            target = c + self.cfg.cost_gamma * (1.0 - d) * self.cost_critic_target(torch.cat([o2, a2], dim=-1))
        qc = self.cost_critic(torch.cat([o, a], dim=-1))
        loss = F.mse_loss(qc, target)
        self.cost_opt.zero_grad(set_to_none=True)
        loss.backward()
        self.cost_opt.step()
        stats.update({"cost_critic_loss": float(loss), "cost_q": float(qc.mean())})
        return stats

    def _actor_loss(self, o, a_pi, logp, alpha) -> torch.Tensor:
        lam = self.multiplier.value
        q1, q2 = self.critic(o, a_pi)
        qc = self.cost_critic(torch.cat([o, a_pi], dim=-1))
        return (alpha * logp - torch.min(q1, q2) + lam * qc).mean() / (1.0 + lam)

    def update(self, buffer, rng) -> dict:
        stats = super().update(buffer, rng)
        stats["lagrange"] = self.multiplier.value
        return stats

    def optimizers(self) -> dict[str, torch.optim.Optimizer]:
        return {**super().optimizers(), "cost": self.cost_opt}

    def _state(self) -> dict:
        return {
            **super()._state(),
            "cost_critic": self.cost_critic.state_dict(),
            "cost_critic_target": self.cost_critic_target.state_dict(),
            "multiplier": self.multiplier.state_dict(),
        }

    def _load_state(self, ckpt: dict) -> None:
        super()._load_state(ckpt)
        self.cost_critic.load_state_dict(ckpt["cost_critic"])
        self.cost_critic_target.load_state_dict(ckpt["cost_critic_target"])
        self.multiplier.load_state_dict(ckpt["multiplier"])
