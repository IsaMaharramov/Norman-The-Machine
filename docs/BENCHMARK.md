# Benchmark specification

`Norman/LoadFollow-v1` is a constrained control task. The controller must make reactor
power follow a grid demand profile for 24 hours, using control rods and soluble
boron, while the plant fights back with temperature feedback and xenon poisoning.

## Episode

- Control interval: 60 s of plant time per `step()` (`control_interval`).
- Horizon: 24 h = 1440 steps (`hours`).
- Initial state: exact equilibrium at the profile's first power level: precursors,
  temperatures, iodine, xenon and samarium at steady state, rods at 25% insertion,
  boron at the cycle's critical concentration.

## Actions

`Box(-1, 1, shape=(2,))`. Positive values always add reactivity.

| Index | Meaning | Full scale |
|---|---|---|
| 0 | rod speed: +1 withdraw, −1 insert | 1/180 of full stroke per second |
| 1 | boron rate: +1 dilute, −1 borate | 3 ppm/min |

With `boron_control=False` the action space is `Box(-1, 1, shape=(1,))`, rods only.

## Observations

`Box(shape=(14,))`, roughly O(1):

| Index | Name | Definition |
|---|---|---|
| 0 | `power` | measured power, fraction of rated (`observation_noise` std added) |
| 1 | `target_next` | demand at the end of this step: the value the reward uses |
| 2–4 | `target_15min`, `target_30min`, `target_60min` | dispatch schedule preview |
| 5 | `rod_insertion` | 0 = fully withdrawn, 1 = fully inserted |
| 6 | `boron_kppm` | boron / 1000 ppm |
| 7 | `fuel_temp_dev_100K` | $(T_f - T_{f,0})/100$ |
| 8 | `coolant_temp_dev_10K` | $(T_c - T_{c,0})/10$ |
| 9 | `xenon` | Xe-135, fraction of full-power equilibrium |
| 10 | `iodine` | I-135, fraction of full-power equilibrium |
| 11 | `reactivity_dollars` | total reactivity / β |
| 12 | `power_rate_5pct_min` | last-step power change, in units of 5%/min |
| 13 | `episode_progress` | t / horizon |

Xenon, iodine and reactivity are not measured directly in a plant, but core-monitoring
systems estimate them online. That is why they are part of the observation.

## Axial task: `Norman/AxialLoadFollow-v1`

Same actions, scenarios and reward, on the 1-D axial core (`core="axial"`, see
[MODEL.md](MODEL.md#axial-core-coreaxial)). The controller now has to manage *where*
the power is, not only how much there is. The observation gains four entries:

| Index | Name | Definition |
|---|---|---|
| 14 | `axial_offset_10pct` | axial offset (top − bottom) / total, in units of 10% |
| 15 | `delta_i_error_band` | $(\Delta I - \Delta I_{target})$ in units of the ±5% band |
| 16 | `xenon_axial_offset_10pct` | axial offset of the xenon inventory, in units of 10% |
| 17 | `peaking_excess` | axial peaking factor $F_z - 1$ |

One limit is added: `axial_offset`, when $|\Delta I - \Delta I_{target}| > 5\%$ of rated
power. Episodes also report `delta_i_rms_pct`, `max_peaking` and `xenon_ao_swing`. The
safety shield leaves this limit to the controller (see
[CONTROLLERS.md](CONTROLLERS.md#safety-shield---shield)).

```bash
norman evaluate --core axial --controller pid --out results/axial_pid.json
norman evaluate --core axial --controller caoc --out results/axial_caoc.json
```

Rods are the only actuator that changes the power shape: inserting them pushes power
toward the bottom. Boron changes reactivity uniformly. Following load while holding
ΔI in band therefore means using the rods for shape and boron for power. If ΔI drifts
during the power change, xenon redistributes and moves the power again hours later.

## Plant task: `Norman/PlantLoadFollow-v1`

The steam generators and turbine are modeled (`secondary=True`, see
[MODEL.md](MODEL.md#steam-generators-and-turbine-secondarytrue)). Grid demand drives
the turbine, and the reactor follows through temperature feedback. The tracking
error is therefore measured on turbine output. The controller's real task is
holding the average coolant temperature on its program,
$T_{ref} = 292 + 16\,P$ °C, while keeping steam pressure inside its limits.

The observation gains four entries (after the axial ones if both are enabled):

| Name | Definition |
|---|---|
| `electric_output` | turbine output, fraction of rated |
| `tavg_error_5K` | $(T_{avg} - T_{ref})$ in units of 5 K |
| `steam_pressure_dev_MPa` | steam pressure minus its full-load value (6.91 MPa) |
| `cold_leg_dev_10K` | $(T_{cl} - 292)$ in units of 10 K |

The reward adds $-0.2\,\rho(\Delta T_{avg}/5\,\text{K})$, and a `steam_pressure`
violation is counted outside 5.5–8.0 MPa. Combine with the axial core through
`core="axial", secondary=True`.

```bash
norman evaluate --plant --controller tavg --out results/plant_tavg.json
```

## SMR tasks: `Norman/SMRLoadFollow-v1` and `Norman/SMRAxialLoadFollow-v1`

The point task on the 160 MWt integral SMR preset (`design="SMR"`, see
[MODEL.md](MODEL.md#design-presets-designsmr)). Actions, observations, scenarios,
reward, limits and protocol are those of `Norman/LoadFollow-v1`, with one exception:
the fuel temperature limit is 478 °C, the same margin over the full-power fuel
temperature as the PWR's 690 °C. All powers are fractions of the SMR's rating, and
energy deficits are in MWh of its 160 MW. The coolant flow is natural circulation, so
it falls with power and the core runs hotter at part load than it would with pumps (an
average coolant temperature of 274.4 °C at half power instead of 271 °C).

The axial task runs on the SMR as `Norman/SMRAxialLoadFollow-v1` (`design="SMR",
core="axial"`), with the observation, ΔI band and target of
`Norman/AxialLoadFollow-v1` on a 2.0 m core (see
[MODEL.md](MODEL.md#the-smr-on-the-axial-core)). The plant task is not available for
this design.

```bash
norman evaluate --design SMR --controller pid --out results/smr_pid.json
norman evaluate --design SMR --core axial --controller pid --out results/smr_axial_pid.json
norman train --design SMR --algo sac-lag --threads 1 --out runs/smr-sac-lag
```

## Reward and cost

Reward per step:

$$r = -\rho\left(\frac{P - P_{target}}{0.05}\right) - 0.005\,(|a_0| + |a_1|),
\qquad
\rho(x) = \begin{cases} x^2 & |x| \le 1 \\ 1 + 2\ln|x| & |x| > 1 \end{cases}$$

The penalty is quadratic inside the ±5% band and logarithmic outside it. It has a
continuous slope at the band edge and never saturates, so being 10% off demand is
always better than being 50% off, and shutting the reactor down (about 7 per step at
full demand) is never as cheap as tracking badly. An earlier version clipped the
penalty at 1, which made every error above 5%, including a shutdown, cost the same;
learned agents then had no signal to recover and settled on shutting down.

Cost per step (`info["cost"]`) is 1 if any operating limit was broken during the step:

| Limit | Value | Meaning |
|---|---|---|
| `overpower` | peak power inside the step > 105% | thermal margin |
| `ramp_rate` | \|ΔP\| > 5% of rated per minute | EUR manoeuvrability limit |
| `fuel_temperature` | average fuel > 690 °C (478 °C for the SMR) | fuel thermal margin |
| `axial_offset` | \|ΔI − ΔI target\| > 5% of rated (axial task only) | power-shape margin |
| `steam_pressure` | outside 5.5–8.0 MPa (plant task only) | turbine supply / relief valves |

Each violation type is also reported in `info["violations"]`, so you can use this
task with constrained-RL methods (Lagrangian SAC/PPO, CPO, safety layers) the same way
as Safety-Gymnasium tasks.

Reactor trip. If peak power inside a step exceeds 109%, the reactor scrams and the
episode terminates. The trip reward is the discounted reward of producing no power
for the rest of the day, $-\sum_{j=0}^{k-1}\gamma^j\rho(P_{target,t+j}/0.05)$ with
$\gamma = 0.99$ over the $k$ remaining steps, which is how the tracking metrics count a
trip as well. A controller therefore cannot raise its return by tripping early.

The margin is small at full power. Withdrawing the rods for a single one-minute step
trips the reactor from 100% at 12% of their maximum speed at beginning of cycle, 17%
at middle and 25% at end of cycle. The end of cycle has the smallest delayed-neutron
fraction but the most negative temperature coefficients (moderator -45 pcm/K against
-12 at beginning of cycle), and the feedback wins. Exploration noise of that size
near full power is enough to trip the plant. `eur_daily`, `fast_ramp` and `duck_curve`
start at full power, so 27 of the 36 benchmark days begin with this margin.

## Scenarios

| Name | Profile |
|---|---|
| `eur_daily` | EUR "12-3-6-3": 12 h at 100%, 3 h ramp to 50%, 6 h at 50%, 3 h ramp back |
| `fast_ramp` | 100 → 50% at 5%/min, 4 h hold, 50 → 100% at 5%/min, then the xenon transient |
| `duck_curve` | Net load after solar and wind: midday dip, steep evening ramp, wind noise |
| `frequency_response` | 90–95% base with secondary frequency-control set-point steps of ±5% |
| `random` | Random holds and ramps (0.5–5%/min) between 50 and 100%, with 40% of holds at full power, for training |

## Evaluation protocol

A leaderboard entry is the mean over 4 scenarios × 3 cycle states (BOC, MOC, EOC) ×
seeds {0, 1, 2} = 36 episodes:

```bash
norman evaluate --controller <name> --out results/<name>.json
```

The SMR task uses the same protocol with `--design SMR`; its files are named
`results/smr_<name>.json`, and the results file records the design.

Metrics per episode (`src/norman/evaluation/metrics.py`):

| Metric | Meaning |
|---|---|
| `rmse_pct`, `mae_pct`, `max_abs_error_pct` | tracking error, % of rated power |
| `time_within_1pct` | fraction of the day within ±1% of demand |
| `energy_deficit_mwh` | thermal energy requested but not delivered |
| `rod_travel_strokes` | total rod travel in full strokes (mechanism wear) |
| `boron_dilution_ppm`, `boration_ppm` | total boron changes (effluent and processing burden) |
| `cost_steps` | steps with any limit violation |
| `viol_<limit>` | steps that broke each limit (`overpower`, `ramp_rate`, ...) |
| `trip` | reactor scram |
| `steps_completed` | steps before the episode ended (the full horizon unless the reactor tripped) |
| `shield_interventions` | steps where the safety shield overrode the controller |
| `return` | sum of rewards; depends on the reward definition, so compare it only between results of the same version |

After a trip, power counts as zero for the rest of the horizon in the tracking
metrics.

## Submitting a result

1. Implement a controller with `reset()` and `act(obs) -> np.ndarray`.
2. Run the protocol above and commit `results/<name>.json`.
3. Open a pull request that adds a row to the README table. Describe the method,
   how many plant-days it trained on, and whether it used the shield.

For learned controllers, also report:

- the training budget in environment steps (one step is one minute of plant time);
- how many independent training seeds were run, with the result of each, not only
  the best;
- how the checkpoint was selected. Select on seeds outside the evaluation set
  {0, 1, 2} and in all three cycle states; the published baselines use seed 1000 on
  all four scenarios at BOC, MOC and EOC. The trip margin differs between cycle
  states, so a checkpoint that is safe at one of them can trip at another.
