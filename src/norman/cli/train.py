from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from norman.agents import ALGORITHMS
from norman.envs.load_follow import LoadFollowEnv
from norman.envs.scenarios import SCENARIOS
from norman.evaluation import CYCLES
from norman.physics.params import DESIGN_PRESETS


def configure(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--algo", default="sac", choices=ALGORITHMS)
    ap.add_argument("--episodes", type=int, help="training episodes (default 250, PPO 750)")
    ap.add_argument("--scenario", default="random", choices=sorted(SCENARIOS))
    ap.add_argument("--cycle", default="random", choices=[*CYCLES, "random"])
    ap.add_argument("--hours", type=float, default=24.0)
    ap.add_argument("--core", default="point", choices=["point", "axial"])
    ap.add_argument("--plant", action="store_true", help="model the steam generators and turbine")
    ap.add_argument("--design", default="PWR", choices=sorted(DESIGN_PRESETS),
                    help="plant design preset; SMR runs on the point core only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, help="validate every N episodes (default 10, PPO 50)")
    ap.add_argument("--eval-hours", type=float, default=24.0)
    ap.add_argument("--eval-cycles", nargs="+", choices=CYCLES, default=list(CYCLES),
                    help="cycle states used for validation (default all three)")
    ap.add_argument("--warmup-steps", type=int, default=5000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--rollout-steps", type=int, default=5760)
    ap.add_argument("--hidden", type=int, default=128, help="units per hidden layer")
    ap.add_argument("--cost-limit", type=float, default=5.0,
                    help="violation minutes per episode allowed by the Lagrangian agents")
    ap.add_argument("--threads", type=int, help="number of CPU threads for torch")
    ap.add_argument("--device", help="torch device (default: GPU if available for SAC, CPU for PPO)")
    ap.add_argument("--out", help="output directory (default runs/<algo>)")
    ap.add_argument("--resume", metavar="DIR",
                    help="continue the run saved in DIR, with the settings in DIR/config.json")


def resumed(args: argparse.Namespace) -> argparse.Namespace:
    out = Path(args.resume)
    config = out / "config.json"
    if not config.exists():
        raise SystemExit(f"{config} not found: nothing to resume")
    ap = argparse.ArgumentParser()
    configure(ap)
    settings = vars(ap.parse_args([]))
    saved = json.loads(config.read_text())
    settings.update({k: v for k, v in saved.items() if k in settings})
    for key in ("episodes", "threads", "device"):
        if getattr(args, key) is not None:
            settings[key] = getattr(args, key)
    settings.update(out=str(out), resume=str(out))
    return argparse.Namespace(**settings)


def main(args: argparse.Namespace) -> None:
    import torch

    from norman.agents import agent_class
    from norman.agents.training import train_off_policy, train_on_policy

    if args.resume:
        args = resumed(args)
    if args.design != "PWR" and (args.core != "point" or args.plant):
        raise SystemExit(f"the {args.design} design is available for the point core without --plant")
    if args.episodes is None:
        args.episodes = 750 if args.algo.startswith("ppo") else 250
    if args.threads:
        torch.set_num_threads(args.threads)
    out = Path(args.out or f"runs/{args.algo}")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    env = LoadFollowEnv(scenario=args.scenario, cycle=args.cycle, hours=args.hours, randomize=True,
                        core=args.core, secondary=args.plant, observation_noise=0.002, design=args.design)
    env.action_space.seed(args.seed)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    cls = agent_class(args.algo)
    on_policy = args.algo.startswith("ppo")
    if on_policy:
        cfg = cls.config_class(hidden=args.hidden, rollout_steps=args.rollout_steps,
                               lagrangian=args.algo == "ppo-lag", cost_limit=args.cost_limit)
    else:
        extra = {"cost_limit": args.cost_limit} if args.algo == "sac-lag" else {}
        cfg = cls.config_class(hidden=args.hidden, batch_size=args.batch_size, warmup_steps=args.warmup_steps,
                               **extra)
    agent = cls(obs_dim, act_dim, cfg, args.device or ("cpu" if on_policy else None))
    settings = {**vars(args), "out": out.as_posix(), "agent": asdict(cfg)}
    (out / "config.json").write_text(json.dumps(settings, indent=2))

    eval_every = args.eval_every or (50 if on_policy else 10)
    train = train_on_policy if on_policy else train_off_policy
    train(env, agent, out, args.episodes, rng, eval_every, args.core, args.plant, args.eval_hours,
          resume=bool(args.resume), eval_cycles=tuple(args.eval_cycles))
