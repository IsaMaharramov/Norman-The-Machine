# Reference controllers

All controllers implement `reset()` and `act(obs) -> action`. Controllers that need
the plant, such as the MPC, also implement `bind(env)`, which the evaluation harness
calls before each episode; `caoc` uses it to check that the axial core is on. Select a
controller with `norman evaluate --controller <name>`.

| Name | Class | Uses | Intended task |
|---|---|---|---|
| `pid` | `PIDController` | observation only | point, axial |
| `caoc` | `CAOCController` | observation only | axial |
| `tavg` | `TavgController` | observation only | plant |
| `mpc` | `MPCController` | full plant state and model | point, plant |
| `sac` | `SACAgent` | observation only | any |
| `sac-lag` | `SACLagrangianAgent` | observation only | any |
| `ppo` | `PPOAgent` | observation only | any |
| `ppo-lag` | `PPOAgent` (Lagrangian) | observation only | any |
| `hold` | `HoldController` | nothing | reference |

`--shield` wraps any of them in the one-step safety shield. The point-task controllers
run unchanged on the small modular reactor (`--design SMR`), and `caoc` on its axial
core: the PID and `caoc` act on the observation, and the MPC and the shield simulate
whichever plant they run on. The released learned agents were trained on the PWR only;
`norman train --design SMR` trains and validates on the small modular reactor.

## PID (`pid`)

Rods follow the power error. With $e = P^{dem}_{t+1} - P_t$, its integral $I$ and the
preview slope $s = (P^{dem}_{t+15} - P^{dem}_{t+1})/14$, the controller asks for a
reactivity change $\Delta\rho = \bar\alpha_P(k_p e + k_i I + s)$ and converts it into a
rod displacement through the local differential worth of the S-curve. A 0.2% deadband
limits rod wear. A slow boron loop dilutes or borates whenever the bank leaves its
band around 25% insertion, so the rods keep margin in both directions.

The S-curve is fixed. On the axial core the worth of the bank follows the power shape,
and with the power at the top of the core it can reach 12 times what the curve says. The
loop then overshoots on fast ramps. `caoc` estimates the worth instead.

## Constant axial offset control (`caoc`)

The classical answer to the axial task, after the load-follow strategy of Morita
(Westinghouse, US patent 4,057,463, filed in 1974). If the axial offset stays at its
target while power changes, xenon stays in balance between the two halves of the core
and no axial oscillation starts.

The controller is the PID with two changes. The first is the reference position of the
bank, which the PID keeps at 25%. With the ΔI error in units of the band,
$e_I = (\Delta I - \Delta I_{target})/5\%$, it becomes

$$r_{ref} = 0.25 + 0.3\,\operatorname{sgn}(e_I)\,\max(|e_I| - 0.5,\ 0), \qquad 0.05 \le r_{ref} \le 0.6$$

and the PID's boron loop carries the bank there. When power shifts to the top of the
core, the reference moves deeper, boron dilutes, and the power loop inserts the bank to
hold power, which pushes the power back down. In the inner half of the band the
controller leaves ΔI alone.

The second is the rod worth. The differential worth of the bank is proportional to the
square of the flux at its tip. With the flux written as its first two modes,
$\phi = \sin \pi z + a \sin 2\pi z$, the amplitude $a$ is the axial offset itself, and the
worth per unit of insertion $z$ is

$$\frac{d\rho}{dz} = \frac{2W}{1 + a^2}\,(\sin \pi z + a \sin 2\pi z)^2$$

For $a = 0$ this is the S-curve. The flux vanishes a little outside the core, so $z$ is
measured on a core extended by 2% at both ends, the 8 cm extrapolation distance of the
PWR. On `fast_ramp` at end of cycle the actual worth reaches 6 times the S-curve, but at
most 2.1 times this estimate. The worst tracking error there is 6.7% in the PWR and 6.2%
in the SMR; with the S-curve it would be 23% and 18%. Extensions from 2% to 6% keep it
below 7% in both designs. Without one the SMR reaches 16%.

The structure was explored on benchmark days of both designs. The gain and the deadband
were then chosen on the PWR with seed 1000, over four scenarios and three cycle states.
`eur_daily` and `fast_ramp` do not depend on the seed, so those days are benchmark days
too. The SMR runs with the same values. The choice is not delicate: over the twelve
tuning days, gains from 0.2 to 0.5 with deadbands from 0.2 to 0.6 leave ΔI outside its
band for 148 to 280 minutes in total, against 7286 for the PID. A smaller deadband uses
more boron.

## T_avg control (`tavg`)

Modeled on PWR rod control. The rod demand combines the temperature error
$e_T = T_{ref}(L) - T_{avg}$, with $T_{ref} = 292 + 16\,L$ °C, and the power mismatch
between turbine load and reactor power:

$$\Delta\rho = k_T\,\bar\alpha_T\,e_T + k_P\,\bar\alpha_P\,(L - P)$$

$e_T$ has a 0.8 K deadband. The rod conversion and the boron band loop are the same as
in the PID. On the plant task this is the right structure: holding temperature lets
the reactor follow the turbine through its own feedback.

## Supervisory MPC (`mpc`)

A model predictive controller that plans boron, the slow actuator, while a feedback
loop moves the rods:

- Inner loop: every minute, the rods are set by the PID (point task) or the T_avg
  controller (plant task), exactly as when those controllers run alone.
- Outer loop: every 5 minutes, the MPC chooses boron rates for six blocks covering the
  next 4 hours (5, 10, 15, 30, 60 and 120 min). Each candidate plan is evaluated by
  simulating the closed loop, plant plus inner controller, on a copy of the plant
  model with 2 s inner steps. The simulation runs in C++ (`cpp/src/planner.cpp`), so the
  MPC needs the compiled extension.
- Objective: a sum of squared residuals for power tracking (or $T_{avg}$ error and
  turbine output on the plant task), soft penalties for ramp rate, overpower, steam
  pressure and rods leaving the 8–50% band, and a small cost on boron use.
- Solver: Gauss-Newton with finite-difference sensitivities and box constraints
  (`scipy.optimize.lsq_linear`), two iterations per plan with a backtracking line
  search. A prediction that fails to converge counts as a very costly plan. The six
  sensitivities are simulated on parallel threads, at most one per block;
  `MPCConfig(threads=1)` keeps it to one thread when many runs share the machine. The
  plan does not depend on the number of threads.
- Information: the demand is known only through the same 60-minute preview the other
  controllers see. Beyond it, the forecast holds the last previewed value.

The MPC reads the full plant state and uses the plant's own equations as its model,
so it is an upper-bound reference for model-based control, not a deployable design.
On the axial task it plans with the point model and the current rod worth table; it
does not predict the power shape.

Planning only boron keeps the optimization small and smooth (six variables). An
earlier version that planned rod positions as well was badly conditioned. Rods act
within seconds and saturate at their limits, so finite-difference gradients over a
4-hour horizon were unreliable. The supervisory structure is also how load-follow
planning is usually organized in practice: the rods handle the fast response, and
anticipation is a boron-scheduling problem.

The closed loop is still sensitive to rounding. When the state handed to the planner
changes by one part in 10^14, the plans agree for a while (about an hour on
`fast_ramp`), then drift apart, and the rest of the day follows a different path.
Across the published run and two runs with the planner's state scaled by 1 ± 10^-14,
the `fast_ramp` day at beginning of cycle on the point task diluted 290 to 410 ppm
before the return to full power and its worst error ranged from 2.8% to 3.5%, while the
worst errors at middle and end of cycle moved by less than 0.01 points and the mean
RMSE over the 36 days stayed between 0.38% and 0.39%. On the plant task the worst
`duck_curve` day strayed 7 to 9 K from the T_avg program. Changes in the last digits
from another compiler or library have the same effect, so other builds reproduce the
MPC results only to within this spread.

## Learned controllers

Four model-free agents are trained with `norman train --algo <name>` and evaluated
with `norman evaluate --controller <name> --checkpoint <file>`. All use two-layer
networks of 128 units and see only the observation.

### Soft Actor-Critic (`sac`)

Off-policy actor-critic with a tanh-squashed Gaussian policy, twin critics and
automatic entropy tuning. It maximizes reward only; the safety cost is not used.

### Lagrangian SAC (`sac-lag`)

SAC with a cost critic $Q_c(s,a)$ trained on the per-step cost, and an actor that
minimizes

$$\frac{\alpha \log\pi(a|s) - \min_j Q_j(s,a) + \lambda\, Q_c(s,a)}{1+\lambda}.$$

The multiplier $\lambda \ge 0$ is updated after each episode by gradient ascent on
$\lambda\,(J_c - d)$, where $J_c$ is the episode cost and $d$ the budget. The step is
normalized with Adam, so $\lambda$ rises and falls at the same rate whatever the size
of the violation (learning rate 0.02, upper bound 20).

### PPO (`ppo`) and Lagrangian PPO (`ppo-lag`)

On-policy clipped PPO with a Gaussian policy and a state-independent standard
deviation. Each update uses a rollout of 5760 steps (four plant-days), generalized
advantage estimation ($\gamma = 0.99$, $\lambda_{GAE} = 0.95$), 10 epochs of 512-step
minibatches, clip ratio 0.2, and stops early when the approximate KL divergence
exceeds 0.03. Separate value networks estimate reward and cost; episodes cut by the
time limit are bootstrapped with the value of the last state. The Lagrangian variant
optimizes the advantage $(\hat A_r - \lambda \hat A_c)/(1+\lambda)$, with reward
advantages standardized and cost advantages centered, and updates $\lambda$ once per
rollout from the mean cost of the episodes it completed.

### Cost budget and trips

The budget is $d = 5$ violation minutes per day (`--cost-limit`). A trip counts as a
violation for every remaining minute of the day: it adds the remaining step count to
$J_c$, and the cost signal at the trip step is the discounted sum
$(1-\gamma^k)/(1-\gamma)$, the discounted count of those minutes. Without this, a trip would look
cheaper to the cost critic than a few minutes over a limit.

### Training protocol

- Training episodes are 24 h on the `random` demand scenario, with the cycle state
  and plant parameters drawn at random (`randomize=True`) and 0.2% noise on the
  measured power. 40% of the holds in that scenario are at full power, where the
  margin to the overpower and trip limits is smallest.
- SAC and Lagrangian SAC train for 250 episodes, the PPO agents for 750. An episode
  is one simulated day (1440 steps) unless the reactor trips and ends it early, which
  is frequent early in training: SAC starts with 5000 steps of random actions, and from
  full power one minute of rod withdrawal at 12-25% of maximum speed trips the reactor
  (see [BENCHMARK.md](BENCHMARK.md)). PPO uses three times as many episodes but still
  finishes first. SAC runs a gradient update at every step, so on one CPU thread a SAC
  run takes two to three times as long as a PPO run.
- Every 10 episodes (SAC) or 50 episodes (PPO) the agent is validated on the four
  benchmark scenarios in all three cycle states with seed 1000, which is not one of
  the benchmark seeds: 12 days. The checkpoint with the lowest
  `rmse + 0.4 * cost + 10 * trips` is kept, where `rmse` and `cost` (violation steps)
  are means per day and `trips` counts the days that ended in a trip. `--eval-cycles`
  chooses the cycle states (`--eval-cycles MOC` validates at middle of cycle only).
  Validation uses its own seed and deterministic actions, so it decides which
  checkpoint is kept but does not change the training run. That makes the rule easy to
  compare: on the same twelve runs, selection at middle of cycle only kept a PPO and a
  Lagrangian PPO checkpoint that tripped 28 times at beginning or end of cycle, and
  selection in all three cycle states kept checkpoints that do not trip there.
- Each algorithm is trained with three seeds. The released checkpoints are seed 0;
  the README also reports the spread over seeds.

### Hyperparameters

| | SAC, Lagrangian SAC | PPO, Lagrangian PPO |
|---|---|---|
| Networks | 2 hidden layers of 128, ReLU | 2 hidden layers of 128, ReLU |
| Optimizer | Adam, learning rate 3e-4 | Adam, learning rate 3e-4 |
| Discount (reward and cost) | 0.99 | 0.99 |
| Data per update | batch of 256 from a 1M buffer | rollout of 5760 steps |
| Updates | 1 per environment step | 10 epochs, minibatches of 512 |
| Exploration | 5000 random steps first | Gaussian, initial std e^-1, learned |
| Entropy | tuned, target minus the number of actions, initial alpha 0.2 | no bonus |
| Target networks | Polyak, tau 0.005 | none |
| Clipping | none | ratio 0.2, gradient norm 0.5 |
| Early stop | none | approximate KL above 0.03 |
| Advantage | none | GAE, lambda 0.95 |
| Multiplier update | after each episode | after each rollout |
| Training episodes | 250 | 750 |
| Validation | every 10 episodes, 12 days | every 50 episodes, 12 days |

For both Lagrangian agents the budget is 5 violation minutes per day and the
multiplier takes Adam-normalized steps of 0.02, between 0 and 20. They also add a cost
critic (SAC) or a cost value network (PPO) of the same size as the reward one.

### Interrupted runs

At every validation the run also writes `resume.pt`. It holds everything the next
episode depends on:

- the networks and their optimizer states;
- the replay buffer (SAC) or the partly filled rollout (PPO);
- the Lagrange multiplier;
- the random number generator states.

The file is replaced atomically, so a crash or power loss during the write leaves the
previous one intact.

```bash
norman train --resume runs/sac-lag_s0                 # continue after a crash or shutdown
norman train --resume runs/sac-lag_s0 --episodes 400  # train a finished run for longer
```

The settings come from the run's `config.json`. Log rows written after the last
`resume.pt` are dropped and the episodes are replayed. The resumed run therefore
produces the same log and the same weights as one that was never interrupted. The
test suite checks this for all four agents.

### Several runs on one machine

The networks are small, so one CPU thread per run (`--threads 1`) is enough, and
seeds are best trained as separate processes. Also set `OMP_NUM_THREADS=1` and
`OPENBLAS_NUM_THREADS=1` before starting them. Otherwise the BLAS libraries behind
NumPy and SciPy reserve a buffer for every core when they are imported. On a 32-thread
laptop this cut each training process from 1.9 GB of committed memory to 0.4 GB, at
the same speed.

## Safety shield (`--shield`)

Runtime assurance in the Simplex style. Before each step, the proposed action is
simulated for one control interval on a copy of the plant. If the prediction trips the
reactor or breaks a limit that the next minute decides (overpower, ramp rate, fuel
temperature, steam pressure), the shield scales the action down in steps of a tenth,
then tries the fallback controller's action and holding still, and applies the first
option that is safe. If none is, it applies the option that breaks the fewest limits,
with a trip worst of all, and between equals the one with the best predicted reward.
Interventions are counted in the results. When the plant then takes an action the
shield simulated, the environment keeps that simulation as the next state instead of
running the minute again, so a shielded day takes little longer than one without the
shield. With `--shield-model-error` the prediction comes from the shield's own model,
and the plant still runs the minute itself.

The shield leaves the ΔI band to the controller. ΔI follows boron and xenon over hours,
so within one minute the only way to protect it is to hold the rods and give up power.
With the band on the shield's list, power falls up to 40% behind demand on the axial
`fast_ramp` with `caoc`, and at end of cycle full power comes back two hours late in the
PWR. Plants do not treat the band as a minute-by-minute limit either. Under constant
axial offset control, the NRC's standard technical specifications for Westinghouse
plants allow one hour outside it in any 24 hours, within wider limits, while power is
between 50% and 90% (NUREG-1431, Vol. 1, Rev. 5, 2021, LCO 3.2.3A).
`SafetyShield(env, protected=...)` takes another list of limits.

### A shield with a wrong model

By default the prediction is exact, because the shield simulates a copy of the plant
itself. On a real plant it would have to work with a model that is slightly wrong. Two
options show what that does:

- `--shield-model-error 0.1` gives the shield its own model. For every episode the
  Doppler, moderator, boron and rod bank coefficients of this model are drawn within
  ±10% of the plant's values. The 10% is an assumption, not a published tolerance.
  Every minute the model takes over the state of the plant and a constant reactivity
  offset that makes its reactivity equal to the plant's, so only the effect of the next
  minute is wrong. Errors in the measured state are not included.
- `--shield-margin 0.005` keeps the predicted peak power half a point of full power
  below the overpower limit, and the predicted ramp half a point per minute below the
  ramp-rate limit. When no option keeps the margin, the shield gives up the margin
  before it breaks a limit.

Minutes per day above the ramp-rate limit on `fast_ramp`. The columns with a wrong
model are means over 24 days, three cycle states with eight models each:

| Task, controller | no shield | exact model | wrong, no margin | 0.25 points | 0.5 points | 1 point |
|---|---|---|---|---|---|---|
| Point, `pid` | 1.7 | 0.0 | 0.7 | 0.5 | 0.1 | 0.0 |
| Axial, `caoc` | 4.3 | 0.0 | 3.1 | 1.3 | 0.1 | 0.0 |
| Plant, `tavg` | 12.7 | 1.0 | 6.0 | 1.9 | 2.5 | 3.2 |
| SMR point, `pid` | 2.0 | 0.0 | 0.9 | 0.3 | 0.0 | 0.0 |
| SMR axial, `caoc` | 5.3 | 0.0 | 4.3 | 1.5 | 0.0 | 0.0 |

Without a margin, a wrong model costs the shield about two fifths of its effect on the
point core and three quarters on the axial core. On both cores half a point of margin
restores almost all of it, and the RMSE rises by at most 0.02 points. A full point holds
power back more than it helps: the mean worst error grows by up to 2.7 points.

The plant task is different, because there the turbine itself ramps at 5%/min. A
reactor held below that rate falls behind, the surplus heat raises the steam pressure,
and after seven or eight minutes no action respects both limits. The shield looks one
minute ahead and does not see this coming. A margin only brings the moment forward, so
a quarter point is the best of the four values, and even with the exact model one
minute a day breaks the limit. Without a margin the wrong model also leaves the
steam-pressure limits for 0.7 minutes a day.

Over all 480 days power goes above the overpower limit in one minute, and no day trips.

The results are in `results/margin/`. One of them is reproduced by:

```bash
norman evaluate --controller pid --scenarios fast_ramp --seeds 0 1 2 3 4 5 6 7 \
  --shield --shield-model-error 0.1 --shield-margin 0.005 --out results/margin/pid_0.005.json
```
