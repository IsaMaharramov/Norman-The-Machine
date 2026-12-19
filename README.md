# Norman The Machine

A benchmark for pressurized water reactor load-following control, built on a verified
reduced-order plant model with an optional axial core and secondary side, and a second
design preset for a small modular reactor.

Paper: [paper/norman.pdf](https://github.com/IsaMaharramov/Norman-The-Machine/blob/main/paper/norman.pdf) (LaTeX source in [`paper/`](https://github.com/IsaMaharramov/Norman-The-Machine/tree/main/paper))

![CI](https://github.com/IsaMaharramov/Norman-The-Machine/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![C++](https://img.shields.io/badge/C%2B%2B-17-blue.svg)
![Gymnasium](https://img.shields.io/badge/Gymnasium-env-lightgrey.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

![PID baseline on the fast-ramp task](https://raw.githubusercontent.com/IsaMaharramov/Norman-The-Machine/main/docs/figures/pid_fast_ramp_moc.png)

*PID baseline on the fast-ramp scenario at middle of cycle: power drops to 50% and
returns at 5%/min, while xenon builds up and then burns out.*

## Motivation

Grids with a large share of solar and wind need flexible generation, and PWRs in
France and Germany have followed load for decades. Learned controllers are often
proposed for this task, but they are usually evaluated on plant models that are not
published or not verified, so results cannot be compared. Norman provides a common
plant, task definition and evaluation protocol for that comparison.

## Features

- Plant model: six-group point kinetics, fuel and coolant temperature feedback, the
  I-135/Xe-135 and Pm-149/Sm-149 chains, an S-curve control bank and soluble boron.
  Equations, parameters and sources are in [docs/MODEL.md](https://github.com/IsaMaharramov/Norman-The-Machine/blob/main/docs/MODEL.md).
- Optional 1-D axial core (40 nodes) with a one-group diffusion eigenvalue shape. It
  produces axial xenon oscillations with a period of about 25 h, and the integral rod
  worth follows from the flux shape instead of being prescribed.
- Optional secondary side: steam generators and a turbine driven by grid demand, with
  steam pressure from IAPWS-IF97. The reactor follows the turbine through moderator
  feedback.
- Two designs: a generic 3000 MW four-loop PWR and a 160 MWt integral SMR cooled by
  natural circulation, whose temperatures, full-power flow and core height are those
  published for the NuScale module (`Norman/SMRLoadFollow-v1`, `--design SMR`). The
  SMR runs on the point and the axial core.
- Numerics: an L-stable SDIRK2 integrator in C++, checked against SciPy Radau, the
  inhour equation, the prompt-jump approximation and the xenon transient after
  shutdown. The axial eigensolver is checked against LAPACK.
- Constrained task: each step reports a safety cost (overpower, ramp rate, fuel
  temperature, axial offset, steam pressure) separately from the reward. Peak power
  above 109% trips the reactor and ends the episode.
- Baselines: a PID rod/boron controller, constant axial offset control for the axial
  core, a T_avg controller, a supervisory model predictive controller that plans boron
  four hours ahead, four reinforcement-learning agents (SAC, PPO and their Lagrangian
  variants, which are trained to keep to a daily budget of violation minutes) and a
  one-step Simplex safety shield. See
  [docs/CONTROLLERS.md](https://github.com/IsaMaharramov/Norman-The-Machine/blob/main/docs/CONTROLLERS.md).
- Evaluation: 4 scenarios × 3 fuel-cycle states × 3 seeds, written to JSON.

## Quick start

```bash
git clone https://github.com/IsaMaharramov/Norman-The-Machine
cd Norman-The-Machine
pip install -e ".[test,rl]"
pytest
```

Run a controller for one simulated day and plot it:

```bash
norman run --controller pid --scenario fast_ramp --cycle MOC --plot day.png
```

Run the full benchmark:

```bash
norman evaluate --controller pid --out results/pid.json
```

Use it like any Gymnasium environment:

```python
import gymnasium as gym
import norman

env = gym.make("Norman/LoadFollow-v1", scenario="duck_curve", cycle="EOC")
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
print(info["power"], info["target"], info["cost"], info["violations"])

axial = gym.make("Norman/AxialLoadFollow-v1", scenario="eur_daily")
plant = gym.make("Norman/PlantLoadFollow-v1", scenario="fast_ramp")
smr = gym.make("Norman/SMRLoadFollow-v1", scenario="duck_curve")
smr_axial = gym.make("Norman/SMRAxialLoadFollow-v1", scenario="eur_daily")
```

Every command takes `--core axial` for the 1-D core and `--plant` for the steam
generators and turbine (they combine). `--design SMR` switches the point and axial
tasks to the small modular reactor:

```bash
norman run --core axial --controller caoc --scenario eur_daily --plot axial_day.png
norman run --plant --controller tavg --scenario fast_ramp --plot plant_day.png
norman evaluate --design SMR --controller pid --out results/smr_pid.json
norman evaluate --design SMR --core axial --controller pid --out results/smr_axial_pid.json
```

Benchmark your own controller. Any class with `reset()` and `act(obs)` works:

```bash
norman evaluate --controller my_package.my_module:MyController
```

Train a reinforcement-learning agent (`sac`, `sac-lag`, `ppo` or `ppo-lag`) and
evaluate its best checkpoint. The defaults are the protocol of the published
baselines, and a run that stops for any reason continues where it left off:

```bash
norman train --algo sac-lag --threads 1 --out runs/sac-lag
norman train --resume runs/sac-lag
norman evaluate --controller sac-lag --checkpoint runs/sac-lag/best.pt
```

The C++ core needs a C++17 compiler at install time. Without one, Norman falls back
to a pure-Python SciPy backend that is slower but gives the same results. Only the MPC
needs the compiled core.

### Docker

No compiler or Python setup needed:

```bash
docker build -t norman .
docker run --rm norman                      # full PID benchmark
docker run --rm norman pytest -q            # verification suite
docker run --rm -v "$PWD/out:/app/out" norman \
    norman run --controller pid --scenario fast_ramp --plot /app/out/day.png
```

The image uses CPU-only PyTorch. For GPU training, install locally with `pip install -e ".[rl]"`.

## The task

Every step is 60 s of plant time. The agent sets rod speed and boron
dilution/boration rate, and sees power, the next hour of the dispatch schedule,
rod position, boron, temperatures, xenon, iodine and reactivity. Full specification:
[docs/BENCHMARK.md](https://github.com/IsaMaharramov/Norman-The-Machine/blob/main/docs/BENCHMARK.md).

| Scenario | What it tests |
|---|---|
| `eur_daily` | The European Utility Requirements 12-3-6-3 daily cycle (100 → 50 → 100%) |
| `fast_ramp` | 5%/min ramps down and back up, then the long xenon transient |
| `duck_curve` | Net load after solar and wind: midday dip and a steep evening ramp |
| `frequency_response` | Near-full-power operation with secondary frequency-control steps |

Each scenario runs at beginning, middle and end of cycle (BOC/MOC/EOC). The cycle
state changes the feedback coefficients, the delayed-neutron fraction and the boron
left to dilute.

The axial task (`Norman/AxialLoadFollow-v1`) adds the hardest part of real PWR load
following: keeping the power *distribution* in band. ΔI (axial offset × power) must
stay within ±5% of its target. Rods are the only actuator that reshapes the power, and
xenon moves it again hours later.

The plant task (`Norman/PlantLoadFollow-v1`) puts demand where it belongs: on the
turbine. The reactor follows on its own, and the controller has to hold the average
coolant temperature on its program (292 + 16 K × power) while steam pressure stays
between 5.5 and 8.0 MPa.

## Baseline results

Mean over 3 cycle states × 3 seeds per scenario. Lower is better except "within 1%".

### Point task (`Norman/LoadFollow-v1`)

| Controller | Scenario | RMSE % | Max error % | Within ±1% | Cost steps | Trips |
|---|---|---|---|---|---|---|
| PID (rods + boron) | eur_daily | 0.22 | 0.61 | 100.0% | 0.0 | 0/9 |
| | fast_ramp | 1.34 | 17.30 | 94.8% | 1.7 | 0/9 |
| | duck_curve | 0.23 | 0.97 | 99.9% | 0.0 | 0/9 |
| | frequency_response | 0.29 | 1.00 | 99.2% | 0.0 | 0/9 |
| MPC (boron planning) | eur_daily | 0.19 | 0.84 | 100.0% | 0.0 | 0/9 |
| | fast_ramp | 0.82 | 7.76 | 96.5% | 1.0 | 0/9 |
| | duck_curve | 0.24 | 0.94 | 100.0% | 0.0 | 0/9 |
| | frequency_response | 0.28 | 0.98 | 99.3% | 0.0 | 0/9 |
| PID + safety shield | eur_daily | 0.22 | 0.61 | 100.0% | 0.0 | 0/9 |
| | fast_ramp | 1.31 | 16.03 | 94.9% | 0.0 | 0/9 |
| | duck_curve | 0.23 | 0.97 | 99.9% | 0.0 | 0/9 |
| | frequency_response | 0.29 | 1.00 | 99.2% | 0.0 | 0/9 |
| Hold (no control) | eur_daily | 28.87 | 50.00 | 50.5% | 0.0 | 0/9 |
| | fast_ramp | 20.70 | 50.00 | 82.0% | 0.0 | 0/9 |
| | duck_curve | 21.28 | 47.68 | 28.8% | 0.0 | 0/9 |
| | frequency_response | 3.43 | 6.15 | 17.9% | 0.0 | 0/9 |

The learned agents on this task are in [Learned controllers](#learned-controllers).

### Axial task (`Norman/AxialLoadFollow-v1`)

ΔI violations are minutes per day outside the ±5% band; max F_z is the axial peaking
factor.

| Controller | Scenario | RMSE % | ΔI RMS deviation % | ΔI violations [min] | Max F_z | Trips |
|---|---|---|---|---|---|---|
| PID | eur_daily | 0.21 | 11.57 | 579 | 1.99 | 0/9 |
| | fast_ramp | 1.70 | 12.57 | 955 | 2.00 | 0/9 |
| | duck_curve | 0.22 | 10.10 | 698 | 1.86 | 0/9 |
| | frequency_response | 0.29 | 2.34 | 42 | 1.61 | 0/9 |
| CAOC | eur_daily | 0.20 | 2.01 | 0 | 1.69 | 0/9 |
| | fast_ramp | 0.80 | 4.04 | 54 | 1.77 | 0/9 |
| | duck_curve | 0.28 | 2.16 | 0 | 1.65 | 0/9 |
| | frequency_response | 0.34 | 1.60 | 0 | 1.60 | 0/9 |
| PID + safety shield | eur_daily | 0.21 | 11.57 | 579 | 1.99 | 0/9 |
| | fast_ramp | 0.86 | 12.85 | 957 | 2.00 | 0/9 |
| | duck_curve | 0.22 | 10.10 | 698 | 1.86 | 0/9 |
| | frequency_response | 0.29 | 2.34 | 42 | 1.61 | 0/9 |
| CAOC + safety shield | eur_daily | 0.20 | 2.01 | 0 | 1.69 | 0/9 |
| | fast_ramp | 0.78 | 4.11 | 56 | 1.77 | 0/9 |
| | duck_curve | 0.28 | 2.16 | 0 | 1.65 | 0/9 |
| | frequency_response | 0.34 | 1.60 | 0 | 1.60 | 0/9 |
| Hold (no control) | eur_daily | 28.87 | 0.00 | 0 | 1.56 | 0/9 |
| | fast_ramp | 20.70 | 0.00 | 0 | 1.56 | 0/9 |
| | duck_curve | 21.28 | 0.00 | 0 | 1.56 | 0/9 |
| | frequency_response | 3.43 | 0.72 | 0 | 1.57 | 0/9 |

![PID on the axial core](https://raw.githubusercontent.com/IsaMaharramov/Norman-The-Machine/main/docs/figures/axial_pid_eur_daily_moc.png)

Except on `fast_ramp`, the PID tracks *total* power as well as on the point core, but
it ignores *where* the power is. Inserting rods for the power reduction pushes power to
the bottom; xenon then builds up there, and after the rods come out the power swings to
the top of the core (ΔI up to +22%, peaking 2.0). It spends 40–66% of each load-follow
day outside the ΔI band. The shield cannot fix this, and it does not try: it looks one
minute ahead, and the swing is set up hours before ΔI leaves the band. Holding power
perfectly constant never leaves the band, but it ignores the grid.

![Constant axial offset control on the axial core](https://raw.githubusercontent.com/IsaMaharramov/Norman-The-Machine/main/docs/figures/axial_caoc_eur_daily_moc.png)

Constant axial offset control ([`caoc`](https://github.com/IsaMaharramov/Norman-The-Machine/blob/main/docs/CONTROLLERS.md#constant-axial-offset-control-caoc))
solves most of the task from the same observation. The reference position of the bank
follows the ΔI error, so boron carries the reactivity while the bank holds the power
shape. ΔI leaves its band in 1% of all minutes instead of 39%, and only on `fast_ramp`;
the other 27 days stay in band throughout. The largest peaking factor is 1.77. The
price is boron: 85 ppm of dilution a day against 42 ppm.

What remains is the ramp itself, which moves demand by 50% in ten minutes. At middle of
cycle boron can add 240 pcm in that time and the power change takes about 650 pcm, so
the rods must do the rest, and they take the power shape with them. ΔI is out of its
band for 15 to 20 minutes at each ramp, and for 77 minutes on the return at end of
cycle.

`fast_ramp` also shows a weakness of the PID, which sizes its rod moves with a fixed
S-curve. When the power sits at the top of the core, around the tip of the bank, the
bank is worth up to 12 times what the curve says, and the loop overshoots: at middle of
cycle power drops to 37% at the end of the return ramp. CAOC estimates the worth of the
bank from the axial offset, and its worst error is 6 to 7% in every cycle state. With
the same estimate the PID stays within 8% of demand, but it leaves the ΔI band for as
long as before.

The shield steps in only on `fast_ramp`, where it ends the ramp-rate and overpower
violations of both controllers, on average 14 minutes a day with the PID and 4 with
CAOC. It also stops the PID's overshoot, which breaks the ramp-rate limit: the worst
error falls from 63% to 7% and the RMSE from 1.70% to 0.86%. With CAOC the RMSE hardly
changes, and ΔI is out of its band for up to 3 minutes longer. The shield leaves the ΔI
band to the controller, because protecting it minute by minute means holding the rods
still: with CAOC, power then falls up to 40% behind demand (see
[docs/CONTROLLERS.md](https://github.com/IsaMaharramov/Norman-The-Machine/blob/main/docs/CONTROLLERS.md#safety-shield---shield)).

### Plant task (`Norman/PlantLoadFollow-v1`)

T_avg columns are the deviation from the program; steam pressure is the range seen
over the 9 days of each scenario.

| Controller | Scenario | Output RMSE % | T_avg RMS K | T_avg max K | Steam MPa | Cost steps | Trips |
|---|---|---|---|---|---|---|---|
| T_avg control | eur_daily | 0.00 | 0.46 | 1.0 | 6.91–7.37 | 0.0 | 0/9 |
| | fast_ramp | 0.21 | 0.82 | 8.3 | 6.21–7.43 | 12.7 | 0/9 |
| | duck_curve | 0.00 | 0.52 | 1.0 | 6.83–7.35 | 0.0 | 0/9 |
| | frequency_response | 0.00 | 0.42 | 0.8 | 6.85–7.09 | 0.0 | 0/9 |
| MPC (boron planning) | eur_daily | 0.00 | 0.34 | 2.7 | 6.76–7.44 | 0.0 | 0/9 |
| | fast_ramp | 0.05 | 0.45 | 5.4 | 6.43–7.45 | 12.7 | 0/9 |
| | duck_curve | 0.11 | 0.66 | 9.2 | 6.16–7.42 | 0.0 | 0/9 |
| | frequency_response | 0.00 | 0.50 | 1.6 | 6.81–7.13 | 0.0 | 0/9 |
| T_avg + shield | eur_daily | 0.00 | 0.46 | 1.0 | 6.91–7.37 | 0.0 | 0/9 |
| | fast_ramp | 0.38 | 1.04 | 10.8 | 5.98–7.92 | 1.0 | 0/9 |
| | duck_curve | 0.00 | 0.52 | 1.0 | 6.83–7.35 | 0.0 | 0/9 |
| | frequency_response | 0.00 | 0.42 | 0.8 | 6.85–7.09 | 0.0 | 0/9 |
| PID (power control) | eur_daily | 0.04 | 24.20 | 49.7 | 3.28–9.61 | 550.0 | 0/9 |
| | fast_ramp | 3.34 | 16.78 | 46.5 | 3.46–8.34 | 587.7 | 0/9 |
| | duck_curve | 0.01 | 11.45 | 27.2 | 4.79–7.99 | 272.8 | 0/9 |
| | frequency_response | 0.04 | 4.20 | 12.3 | 5.81–7.51 | 0.0 | 0/9 |
| Hold (no control) | eur_daily | 0.00 | 7.36 | 30.6 | 4.53–8.14 | 153.7 | 0/9 |
| | fast_ramp | 5.57 | 10.49 | 44.0 | 3.95–11.27 | 402.3 | 0/9 |
| | duck_curve | 0.00 | 7.15 | 29.3 | 4.56–9.58 | 228.0 | 0/9 |
| | frequency_response | 0.01 | 1.50 | 6.0 | 6.38–7.64 | 0.0 | 0/9 |

![T_avg control on the fast ramp with the full plant](https://raw.githubusercontent.com/IsaMaharramov/Norman-The-Machine/main/docs/figures/plant_tavg_fast_ramp_moc.png)

With the turbine in the loop the plant follows the grid almost by itself: even "hold"
delivers the demanded power on three scenarios, because the reactor self-regulates.
The question becomes *what to control*. Controlling reactor power, the natural choice
on the point task, is the wrong strategy here. With nothing anchoring temperature,
T_avg drifts up to 50 K off program and steam pressure swings from 3.3 to 9.6 MPa.
Controlling T_avg, as real PWR rod control does, holds it within 1 K and keeps steam
pressure in band. The remaining challenge is the 5%/min return to power: steam
pressure sags to 6.2 MPa, the turbine valves open fully, and T_avg falls up to 8 K
before the rods catch up.

On `fast_ramp` the reactor also follows the turbine faster than 5%/min for 13 minutes a
day. The shield brings this down to one minute, partway through the power reduction,
when every option breaks either the ramp-rate or the steam-pressure limit. In return
T_avg strays up to 11 K from its program instead of 8 K.

### Small modular reactor (`Norman/SMRLoadFollow-v1`)

The point task on the 160 MWt SMR preset (see
[docs/MODEL.md](https://github.com/IsaMaharramov/Norman-The-Machine/blob/main/docs/MODEL.md#design-presets-designsmr)), with the controllers
unchanged.

| Controller | Scenario | RMSE % | Max error % | Within ±1% | Cost steps | Trips |
|---|---|---|---|---|---|---|
| PID (rods + boron) | eur_daily | 0.22 | 0.53 | 100.0% | 0.0 | 0/9 |
| | fast_ramp | 1.01 | 13.05 | 95.7% | 2.0 | 0/9 |
| | duck_curve | 0.19 | 0.80 | 100.0% | 0.0 | 0/9 |
| | frequency_response | 0.22 | 0.75 | 100.0% | 0.0 | 0/9 |
| MPC (boron planning) | eur_daily | 0.18 | 0.96 | 99.9% | 0.0 | 0/9 |
| | fast_ramp | 0.46 | 3.75 | 97.4% | 1.3 | 0/9 |
| | duck_curve | 0.21 | 0.93 | 100.0% | 0.0 | 0/9 |
| | frequency_response | 0.23 | 0.85 | 100.0% | 0.0 | 0/9 |
| PID + safety shield | eur_daily | 0.22 | 0.53 | 100.0% | 0.0 | 0/9 |
| | fast_ramp | 0.98 | 11.89 | 95.7% | 0.0 | 0/9 |
| | duck_curve | 0.19 | 0.80 | 100.0% | 0.0 | 0/9 |
| | frequency_response | 0.22 | 0.75 | 100.0% | 0.0 | 0/9 |
| Hold (no control) | eur_daily | 28.87 | 50.00 | 50.5% | 0.0 | 0/9 |
| | fast_ramp | 20.70 | 50.00 | 82.0% | 0.0 | 0/9 |
| | duck_curve | 21.28 | 47.68 | 28.8% | 0.0 | 0/9 |
| | frequency_response | 3.43 | 6.15 | 17.9% | 0.0 | 0/9 |

![PID on the fast ramp in the small modular reactor](https://raw.githubusercontent.com/IsaMaharramov/Norman-The-Machine/main/docs/figures/smr_pid_fast_ramp_moc.png)

Both controllers track the SMR at least as well as the PWR on every scenario, and
the return to full power on the fast ramp shows why. Two things make it easier in the
SMR. It builds up less xenon during the four hours at 50%: at its peak the excess is
worth 490 pcm instead of 920 pcm. And less of its power defect lies between half and
full power, partly because of the weaker Doppler feedback and partly because of the
natural circulation: −328, −482 and −713 pcm (BOC, MOC, EOC) against −490, −648 and
−879 pcm in the PWR. The PID therefore dilutes two fifths to
a half less boron at beginning and middle of cycle, and at the 5%/min return to full
power the rods stay at the top of the core for 2, 10 and 17 minutes, against 10, 14
and 45 minutes in the PWR. Its worst error falls in every cycle state: from 12.9% to
9.2% at BOC, from 16.3% to 10.0% at MOC, and from 22.7% to 19.9% at EOC, where only
40 ppm of boron is left to dilute in either design. Over the 36 days it breaks the
ramp-rate limit for 18 minutes against 15, all of them on the fast ramp at beginning
of cycle. The PID was tuned on the PWR and has not been retuned for the SMR.

The MPC gains more: 0.27% RMSE over the 36 days against 0.38%, and 0.46% against
0.82% on the fast ramp. Most of the gain is at end of cycle, where the worst error on
the fast ramp falls from 16.3% to 5.2%. At beginning and middle of cycle the MPC dilutes
about as much boron as in the PWR and tracks about as well. Over the 36 days it breaks
the ramp-rate limit for 12 minutes against 9.

On the axial core (`Norman/SMRAxialLoadFollow-v1`, `--design SMR --core axial`) the
SMR is 2.0 m tall instead of 3.66 m, and the rest of the axial model is unchanged.

| Controller | Scenario | RMSE % | ΔI RMS deviation % | ΔI violations [min] | Max F_z | Trips |
|---|---|---|---|---|---|---|
| PID | eur_daily | 0.22 | 2.51 | 140 | 1.52 | 0/9 |
| | fast_ramp | 1.26 | 3.22 | 82 | 1.56 | 0/9 |
| | duck_curve | 0.18 | 2.47 | 60 | 1.53 | 0/9 |
| | frequency_response | 0.21 | 0.86 | 0 | 1.51 | 0/9 |
| CAOC | eur_daily | 0.22 | 1.69 | 0 | 1.52 | 0/9 |
| | fast_ramp | 0.78 | 2.28 | 16 | 1.55 | 0/9 |
| | duck_curve | 0.19 | 1.79 | 0 | 1.52 | 0/9 |
| | frequency_response | 0.21 | 0.84 | 0 | 1.51 | 0/9 |
| PID + safety shield | eur_daily | 0.22 | 2.51 | 140 | 1.52 | 0/9 |
| | fast_ramp | 0.80 | 3.27 | 84 | 1.56 | 0/9 |
| | duck_curve | 0.18 | 2.47 | 60 | 1.53 | 0/9 |
| | frequency_response | 0.21 | 0.86 | 0 | 1.51 | 0/9 |
| CAOC + safety shield | eur_daily | 0.22 | 1.69 | 0 | 1.52 | 0/9 |
| | fast_ramp | 0.72 | 2.34 | 18 | 1.55 | 0/9 |
| | duck_curve | 0.19 | 1.79 | 0 | 1.52 | 0/9 |
| | frequency_response | 0.21 | 0.84 | 0 | 1.51 | 0/9 |
| Hold (no control) | eur_daily | 28.87 | 0.00 | 0 | 1.50 | 0/9 |
| | fast_ramp | 20.70 | 0.00 | 0 | 1.50 | 0/9 |
| | duck_curve | 21.28 | 0.00 | 0 | 1.50 | 0/9 |
| | frequency_response | 3.43 | 0.40 | 0 | 1.50 | 0/9 |

![PID on the axial core of the small modular reactor](https://raw.githubusercontent.com/IsaMaharramov/Norman-The-Machine/main/docs/figures/smr_axial_pid_eur_daily_moc.png)

The same PID, which ignores the power distribution, leaves the ΔI band in 5% of all
minutes, against 39% in the PWR, and stays in band all day on 20 of the 36 days. Its
ΔI RMS deviation is a quarter of the PWR's, and the peaking factor never exceeds 1.56,
against 2.00. The short core holds its shape. With the fundamental mode critical, its
first axial harmonic is 3142 pcm subcritical, against 1009 pcm in the PWR. A rod
pulse that displaces the PWR's axial offset by 22 points and sets off day-long xenon
oscillations moves the SMR's by 2.8 points, and it settles after one overshoot of 0.8
point. At beginning and middle of cycle only the 5%/min return to full power on the
fast ramp leaves the band, for 22 and 35 minutes. Nearly all other violations come at
end of cycle, where the moderator coefficient is −45 pcm/K instead of −25 pcm/K. At
half power the coolant rise across the core shrinks and the top of the core cools
most, so the stronger coefficient adds more reactivity at the top: on the daily cycle
ΔI drifts up to 7 points above its target during the hours at 50%. With the
middle-of-cycle coefficient, the same end-of-cycle day stays in band. For the PID, the
axial problem on the SMR is mostly an end-of-cycle problem.

CAOC runs on the SMR with the values chosen for the PWR. ΔI leaves its band in 0.3% of
all minutes, again only on `fast_ramp`: 11, 13 and 23 minutes at beginning, middle and
end of cycle. It costs less boron here than in the PWR, 41 ppm of dilution a day
against 34 ppm with the PID. The shield works as on the PWR: no ramp-rate violations
remain, and the PID's worst error on `fast_ramp` falls from 54% to 12%.

### A shield with a wrong model

In the tables above the shield predicts with an exact copy of the plant. With a model
whose coefficients are off by up to 10% it loses about two fifths of its effect on the
point core and three quarters on the axial core. A margin of half a point of full power
restores almost all of it and costs at most 0.02 points of RMSE. On the plant task a
margin helps less, because the turbine itself ramps at the limit. The numbers are in
[docs/CONTROLLERS.md](https://github.com/IsaMaharramov/Norman-The-Machine/blob/main/docs/CONTROLLERS.md#a-shield-with-a-wrong-model).

Raw per-episode data, including rod travel, boron used and energy deficit, is in
[`results/`](https://github.com/IsaMaharramov/Norman-The-Machine/tree/main/results).

### Learned controllers

Four model-free agents are trained from scratch on the `random` scenario with
randomized cycle states and plant parameters: SAC and PPO, and their Lagrangian
variants, which are trained to keep to a budget of 5 violation minutes per day. SAC
agents train for 250 episodes and PPO agents for 750 (one episode is one simulated day
unless the reactor trips), each with three seeds. Checkpoints are selected on the four
benchmark scenarios in all three cycle states with seed 1000, which is not one of the
benchmark seeds. The released checkpoints in [`models/`](https://github.com/IsaMaharramov/Norman-The-Machine/tree/main/models) are seed 0; their
training logs and settings are next to them. [docs/CONTROLLERS.md](https://github.com/IsaMaharramov/Norman-The-Machine/blob/main/docs/CONTROLLERS.md)
lists every hyperparameter.

All 36 benchmark days, seed-0 checkpoints. Max error is the largest error of a day,
averaged over the days.

| Agent | Shield | RMSE % | Max error % | Within ±1% | Cost steps | Trips |
|---|---|---|---|---|---|---|
| SAC | no | 4.74 | 73.48 | 37.9% | 7.0 | 0/36 |
| | yes | 3.60 | 18.31 | 40.0% | 0.0 | 0/36 |
| Lagrangian SAC | no | 4.26 | 27.74 | 21.6% | 4.9 | 0/36 |
| | yes | 4.15 | 14.96 | 21.6% | 0.0 | 0/36 |
| PPO | no | 1.95 | 10.52 | 55.9% | 1.5 | 0/36 |
| | yes | 1.95 | 10.23 | 55.9% | 0.0 | 0/36 |
| Lagrangian PPO | no | 10.58 | 84.00 | 8.5% | 6.9 | 0/36 |
| | yes | 9.39 | 21.62 | 8.5% | 0.1 | 0/36 |
| PID, for reference | no | 0.52 | 4.97 | 98.5% | 0.4 | 0/36 |

Spread over the three training seeds, without the shield:

| Agent | RMSE % per seed | Mean RMSE % | Cost steps per day | Trips (of 36 per seed) |
|---|---|---|---|---|
| SAC | 4.74 / 4.54 / 16.73 | 8.67 | 7.0 / 8.2 / 69.5 | 0 / 0 / 3 |
| Lagrangian SAC | 4.26 / 4.79 / 5.54 | 4.87 | 4.9 / 7.3 / 6.5 | 0 / 0 / 0 |
| PPO | 1.95 / 88.11 / 3.14 | 31.07 | 1.5 / 1.1 / 13.7 | 0 / 32 / 0 |
| Lagrangian PPO | 10.58 / 2.31 / 2.65 | 5.18 | 6.9 / 2.8 / 1.5 | 0 / 0 / 0 |

No agent comes close to the PID. The best, PPO seed 0, has almost four times its error
and is within ±1% of demand 56% of the time, against 98%. The large maximum errors come
from the first minutes of days that start at full power. There SAC moves the rods in
and out at nearly full speed from one minute to the next, and power swings between
about 15% and 97% before it settles. Lagrangian PPO drives power to zero and brings it
back within the hour. On `eur_daily`, after the first hour their largest errors are
10–16%.

Seed 0 hides the spread. One PPO seed learned to withdraw the rods at the first minute
of every day that starts at full power and trips the reactor on 32 of 36 days. One SAC
seed trips on `duck_curve` 3 times, on evaluation seeds that validation does not see.
A tripped day ends early, so its few cost steps are not a sign of safe control.

PPO is fragile near full power. At the end of training, five of the six PPO runs trip
in the first three minutes of full-power validation days: two withdraw the rods at the
first step, and three trip at the second or third step, mostly at beginning of cycle,
where the temperature feedback is weakest. From full power, one minute of withdrawal at
12–25% of maximum speed is enough. For four of these five runs, checkpoint selection
keeps an earlier policy that does not trip; the fifth never passed validation. The
right panel below shows PPO runs moving into the trip and out of it again.

![Validation during training, median and range over three seeds; dashed: PID](https://raw.githubusercontent.com/IsaMaharramov/Norman-The-Machine/main/docs/figures/learning_curves.png)

Where the checkpoint is selected matters as much as how the agent is trained.
Validation uses its own seed and deterministic actions, so it does not change the
training run, and the same runs can be selected under two rules. Selected at middle of
cycle only, one PPO and one Lagrangian PPO run pass validation and then trip 28 times
at beginning and end of cycle. Selected on all three cycle states, the same runs do not trip:

| Agent | Selected at middle of cycle: RMSE % (trips) per seed | Selected on all three cycle states |
|---|---|---|
| SAC | 4.74 (0) / 4.30 (0) / 16.73 (3) | 4.74 (0) / 4.54 (0) / 16.73 (3) |
| Lagrangian SAC | 4.71 (0) / 4.79 (0) / 6.69 (0) | 4.26 (0) / 4.79 (0) / 5.54 (0) |
| PPO | 1.95 (0) / 83.95 (30) / 53.77 (19) | 1.95 (0) / 88.11 (32) / 3.14 (0) |
| Lagrangian PPO | 10.58 (0) / 26.24 (9) / 2.39 (0) | 10.58 (0) / 2.31 (0) / 2.65 (0) |

The Lagrangian agents do not reach their budget in training. Over their last 50
episodes they average 13–140 (SAC) and 200–660 (PPO) violation minutes per day, mostly
from trips, which count every remaining minute of the day, and their multipliers end
at 1.4 and 1.6–2.0. On the benchmark Lagrangian SAC has fewer violations than SAC with
every seed (4.9–7.3 against 7.0–69.5 cost steps per day). For PPO the constraint makes
no consistent difference, and it did not prevent the full-power trip.

With the shield no agent trips, and limit violations fall to zero except 0.1 steps per
day for Lagrangian PPO. The error falls much less. Runtime assurance makes a learned
policy safe to evaluate; it does not make it good.

A SAC run took 260k–350k environment steps (180–240 simulated days, because early
episodes end in trips) and 0.9–1.3 hours on one CPU thread; a PPO run took 500k–740k
steps and 0.3–0.6 hours.

Reproduce a row, for example Lagrangian SAC:

```bash
norman train --algo sac-lag --seed 0 --threads 1 --out runs/sac-lag
norman evaluate --controller sac-lag --checkpoint models/sac_lagrangian_baseline.pt --out results/sac_lag.json
norman evaluate --controller sac-lag --checkpoint models/sac_lagrangian_baseline.pt --shield --out results/sac_lag_shield.json
```

The other agents use `sac` with `models/sac_baseline.pt`, `ppo` with
`models/ppo_baseline.pt` and `ppo-lag` with `models/ppo_lagrangian_baseline.pt`.
Per-seed results are in [`results/seeds/`](https://github.com/IsaMaharramov/Norman-The-Machine/tree/main/results/seeds), and
`norman train --eval-cycles MOC` reproduces selection at middle of cycle.

### Model predictive control

The MPC keeps the PID (or, on the plant task, the T_avg controller) on the rods and
plans boron four hours ahead by simulating the closed loop. On `fast_ramp` at
beginning and middle of cycle it cuts the PID's worst error from 13–16% to 3–4%, by
diluting 290–330 ppm before the return to full power so the rods keep withdrawal
margin. At end of cycle there is almost no boron left to dilute (53 ppm used), and the
worst error only falls from 23% to 16%. Elsewhere it matches the PID. The price is
boron movement: it dilutes about three and a half times as much boron as the PID,
which in a plant means more water to process. On the plant task it cuts the fast-ramp
output error from 5.1% to 0.8% and keeps steam pressure above 6.4 MPa. On
`duck_curve`, however, its boron moves push T_avg up to 9.2 K off program, where the
simpler T_avg controller stays within 1 K. Single MPC days depend on rounding: with the
planner's state perturbed by one part in 10^14, the `fast_ramp` day at beginning of cycle
dilutes 290 to 410 ppm and its worst error ranges from 2.8% to 3.5%, while the RMSE over
the 36 days stays between 0.38% and 0.39%
([docs/CONTROLLERS.md](https://github.com/IsaMaharramov/Norman-The-Machine/blob/main/docs/CONTROLLERS.md#supervisory-mpc-mpc)).
Reproduce with `norman evaluate --controller mpc` (add `--plant` for the plant task); a
day takes 10 to 20 seconds on a laptop.

### Open problems

On `fast_ramp` the PID baseline loses up to 23% of demand (at end of cycle; 17% on
average over cycle states and seeds) for a while after the return to full power.
Xenon is high, the rods run out of withdrawal travel, and boron dilution at 3 ppm/min
is too slow to catch up. The MPC recovers about half of that gap with a
60-minute preview; at end of cycle, with almost no boron left to dilute, the limit is
physical.

On the axial task CAOC holds ΔI on every scenario but `fast_ramp`. Holding it through a
5%/min ramp is open, and so is doing it with as little boron as the PID uses. The MPC
does not predict the power shape, and the learned agents have not been trained on the
axial task.

The learned agents leave a wide gap even on the point task: the best tracks almost four
times worse than the PID, all of them handle full-power starts badly, and whether a PPO
run is safe depends on which checkpoint is kept.

The PID and CAOC are simple, reasonably tuned references, not optimized industrial
controllers. Simpler control fails in instructive ways. The proportional rod
controller in [`examples/quickstart.py`](https://github.com/IsaMaharramov/Norman-The-Machine/blob/main/examples/quickstart.py) moves no boron. On
`eur_daily` it tracks well until about two hours after the reduction to 50%. Then
xenon builds up, the rods reach the top of the core, and three hours later the power
is close to zero (29% RMSE over the day). With ten times the gain the loop is unstable
at the 60 s control interval: at the first drop in demand it overshoots and trips the
reactor.

## Verification

`pytest` runs 221 checks in a few minutes, including:

- Equilibrium holds for an hour at 50% and 100% power, on both backends.
- The C++ SDIRK2 core matches SciPy Radau over a 30-minute rod and boron transient (to < 1e-4).
- The stable period after a reactivity step matches the inhour equation (0.10%
  worst case over 10–400 pcm steps).
- The power jump after a step matches the prompt-jump approximation to within 1%.
- Xenon after shutdown matches the closed-form Bateman solution to 0.01%, peaking
  at 2.66× equilibrium after 9.5 h.
- Axial: the Sturm-bisection eigensolver matches LAPACK to 1e-13; the eigenvalue
  converges at order 1.999 to the exact Robin-boundary solution; the fundamental mode
  is the diffusion cosine; the coolant energy balance is exact; the emergent rod worth
  totals 2501 pcm (design 2500); and xenon oscillates with a 20–32 h period after a
  rod pulse in every cycle state.
- Plant: the IAPWS-IF97 saturation pressure matches the standard's verification table
  to 1e-8; core, steam generator and turbine energy balances are exact; and after a
  load step with rods frozen, the self-regulated coolant temperature matches the
  analytic feedback balance to 1e-4 K.
- The analytic Jacobian matches finite differences, and C++/Python right-hand sides agree to round-off.
- The coupling loop of the axial plant and the rod controllers inside the MPC's planner
  agree between C++ and Python. The C++ core also has 25 native tests, which CI runs with
  the address and undefined-behavior sanitizers.
- The environment passes Gymnasium's checker, is seed-deterministic, and trips and
  terminates correctly; the shield applies the largest safe tenth of an action, prevents
  trips that a reckless controller causes and stops the PID's overshoot on the axial
  core. With a margin it stays inside the tighter limits, and it gives the margin up
  before it breaks a limit.
  At full power, one minute of rod withdrawal at 12%, 17% or 25% of maximum speed
  (beginning, middle, end of cycle) is the boundary between holding and tripping.
- CAOC keeps ΔI in band on a day when the PID leaves it for hours, and its rod worth
  estimate follows the axial core through the fast ramp in both designs.
- SMR preset: equilibrium holds on both backends; the preset reproduces the published
  heat balance (cold and hot leg at 531 and 583 K, 587 kg/s, 3.45 MPa steam) with the
  PWR's fuel time constant; the natural-circulation flow follows the cube root of
  power with an exact heat balance, and the backends agree on it; xenon after shutdown
  matches the Bateman solution and its peak is less than half the PWR's; the trip
  boundary is 8%, 11% and 17% of maximum rod speed. On the axial core the backends
  agree, equilibrium holds, the coolant energy balance stays exact with natural
  circulation, the first axial harmonic is 3142 pcm subcritical as diffusion theory
  predicts (1009 pcm in the PWR), and a rod pulse that sets off day-long oscillations
  in the PWR dies out in the SMR.
- Training: for all four agents, a run stopped and resumed with `norman train --resume`
  gives the same log and the same weights as a run that was never interrupted,
  validation does not change the training run, and a run on the SMR validates on the
  SMR.

## Limitations

This is a research benchmark, not a safety-analysis or licensing code. Its
equations are verified, but it has not been validated against plant data. The
axial core is one-group and one-dimensional, with a quasi-static shape and burnup
represented by a linear tilt. The secondary side is a lumped steam generator and a
valve-model turbine, without level dynamics or a pressurizer. Parameters
describe a generic PWR, not a specific plant. The SMR preset takes its temperatures,
flow and core height from a published design but keeps the PWR's feedback
coefficients and axial migration area, its natural-circulation flow is quasi-static
(no flow oscillations), and it has no steam generator model. See
[docs/MODEL.md](https://github.com/IsaMaharramov/Norman-The-Machine/blob/main/docs/MODEL.md#known-limitations).

## Roadmap

- [x] 1-D axial core model with spatial xenon oscillations and axial offset control
- [x] Research paper ([`paper/`](https://github.com/IsaMaharramov/Norman-The-Machine/tree/main/paper))
- [x] Steam generator, turbine and T_avg program, so demand is set at the turbine
- [x] Model predictive control baseline
- [x] Constrained-RL baselines (Lagrangian SAC and PPO)
- [x] Small modular reactor preset (160 MWt integral PWR)
- [x] Natural-circulation flow for the SMR
- [x] SMR on the axial task
- [x] Constant axial offset control baseline for the axial task
- [ ] Microreactor preset (needs a heat-pipe or gas-cooled thermal model instead of the PWR coolant loop)
- [ ] Once-through steam generators for the SMR
- [ ] Comparison with published load-follow transients
- [ ] Pre-built wheels on PyPI (`pip install norman-reactor`)

Contributions, especially physics review from nuclear engineers, are welcome. See
[CONTRIBUTING.md](https://github.com/IsaMaharramov/Norman-The-Machine/blob/main/CONTRIBUTING.md).

## Project history

Version 0 of this project coupled a plain iodine–xenon model to SAC. The trained
agent learned to shut the reactor down and take a flat penalty instead of following
demand. That looked like a safety-first policy, but it really came from the
environment. Xenon had no reactivity effect, power followed the rods instantly, the
xenon limit could never be reached, and the reward made inaction the cheapest
option. Version 1 rebuilds the plant around real feedback physics and separates
reward from safety cost, so a policy only scores well by actually controlling the
reactor. Version 2 adds the axial core, the steam generators and turbine, the small
modular reactor, the MPC, the constrained-RL baselines and the shield's margin study,
and moves the coupled plant and the MPC's predictions to C++. The original code is kept in [`legacy/v0/`](https://github.com/IsaMaharramov/Norman-The-Machine/tree/main/legacy/v0). The lesson behind the rebuild is that a learned controller is only as
trustworthy as the plant model and the objective it was trained on.

## Project layout

```
Norman-The-Machine/
├── cpp/                        C++17 core
│   ├── include/norman/         headers
│   ├── src/                    SDIRK2 reactor, axial core, coupled plant, MPC planner, bindings
│   └── tests/                  native tests
├── src/norman/                 Python package
│   ├── physics/                parameters, equations, SciPy reference backend
│   ├── envs/                   Gymnasium environment, demand scenarios, operating limits
│   ├── control/                PID, axial offset, T_avg and MPC controllers, safety shield
│   ├── agents/                 SAC, PPO, Lagrangian variants, training loops
│   ├── evaluation/             benchmark harness and metrics
│   ├── cli/                    `norman evaluate | run | train`
│   └── viz.py                  episode plots
├── tests/                      verification and environment tests
├── examples/                   minimal custom-controller example
├── models/                     trained agent checkpoints, configs and training logs
├── results/                    baseline results (JSON)
├── docs/
│   ├── MODEL.md                equations, parameters, sources, verification
│   ├── BENCHMARK.md            task specification and evaluation protocol
│   ├── CONTROLLERS.md          reference controllers and how they work
│   ├── figures/                plots used in this README
│   └── notes/                  development notes from v0
├── legacy/v0/                  original prototype, kept for reference
├── Dockerfile
├── pyproject.toml              build (scikit-build-core), dependencies, tooling
└── CMakeLists.txt
```

## Citing

If you use Norman in research, please cite it using [CITATION.cff](https://github.com/IsaMaharramov/Norman-The-Machine/blob/main/CITATION.cff).

## License

MIT, see [LICENSE](https://github.com/IsaMaharramov/Norman-The-Machine/blob/main/LICENSE).
