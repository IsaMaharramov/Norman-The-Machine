from __future__ import annotations

ALGORITHMS = ("sac", "sac-lag", "ppo", "ppo-lag")


def agent_class(algo: str):
    if algo == "sac":
        from norman.agents.sac import SACAgent

        return SACAgent
    if algo == "sac-lag":
        from norman.agents.sac_lagrangian import SACLagrangianAgent

        return SACLagrangianAgent
    if algo in ("ppo", "ppo-lag"):
        from norman.agents.ppo import PPOAgent

        return PPOAgent
    raise ValueError(f"unknown algorithm '{algo}'")


def load_agent(path: str, device: str | None = None):
    import torch

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return agent_class(ckpt.get("algo", "sac")).from_checkpoint(ckpt, device)
