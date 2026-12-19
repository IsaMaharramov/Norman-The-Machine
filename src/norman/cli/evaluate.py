from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

from norman import __version__
from norman.envs.scenarios import BENCHMARK_SCENARIOS, SCENARIOS
from norman.evaluation import CYCLES, evaluate, markdown_table
from norman.physics.params import DESIGN_PRESETS


def configure(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--controller", default="pid",
                    help="pid, caoc, tavg, mpc, hold, sac, sac-lag, ppo, ppo-lag, or module:Class")
    ap.add_argument("--checkpoint")
    ap.add_argument("--scenarios", nargs="+", default=list(BENCHMARK_SCENARIOS), choices=sorted(SCENARIOS))
    ap.add_argument("--cycles", nargs="+", default=list(CYCLES), choices=list(CYCLES))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--shield", action="store_true", help="wrap the controller in the Simplex safety shield")
    ap.add_argument("--shield-margin", type=float, default=0.0,
                    help="distance the shield keeps from the power limits, as a fraction of full power")
    ap.add_argument("--shield-model-error", type=float, default=0.0,
                    help="largest relative error of each coefficient in the shield's model")
    ap.add_argument("--rods-only", action="store_true", help="disable boron control")
    ap.add_argument("--backend", default="auto", choices=["auto", "cpp", "python"])
    ap.add_argument("--hours", type=float, default=24.0)
    ap.add_argument("--core", default="point", choices=["point", "axial"])
    ap.add_argument("--plant", action="store_true", help="model the steam generators and turbine")
    ap.add_argument("--design", default="PWR", choices=sorted(DESIGN_PRESETS),
                    help="plant design preset; SMR runs without --plant")
    ap.add_argument("--out", help="write per-episode results to this JSON file")


def main(args: argparse.Namespace) -> None:
    if args.design != "PWR" and args.plant:
        raise SystemExit(f"the {args.design} design is not available with --plant")
    if args.controller == "caoc" and args.core != "axial":
        raise SystemExit("the caoc controller needs --core axial")
    if not args.shield and (args.shield_margin or args.shield_model_error):
        raise SystemExit("--shield-margin and --shield-model-error need --shield")
    label = args.controller + ("+shield" if args.shield else "") + (" (axial)" if args.core == "axial" else "")
    label += " (plant)" if args.plant else ""
    label += f" ({args.design})" if args.design != "PWR" else ""
    rows = evaluate(args.controller, args.scenarios, args.cycles, args.seeds, args.shield,
                    args.checkpoint, args.backend, args.hours, not args.rods_only, core=args.core,
                    secondary=args.plant, design=args.design, shield_margin=args.shield_margin,
                    shield_model_error=args.shield_model_error)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        meta = {"controller": label, "checkpoint": args.checkpoint, "norman_version": __version__,
                "python": platform.python_version(), "boron_control": not args.rods_only,
                "core": args.core, "secondary": args.plant, "design": args.design}
        if args.shield_margin or args.shield_model_error:
            meta |= {"shield_margin": args.shield_margin, "shield_model_error": args.shield_model_error}
        out.write_text(json.dumps({"meta": meta, "episodes": rows}, indent=2))
    print()
    print(markdown_table(label, rows))
    if args.out:
        print(f"\nresults written to {args.out}")
