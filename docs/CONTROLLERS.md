# Reference controllers

All controllers implement `reset()` and `act(obs) -> action`. Controllers that need
the plant, such as the MPC, also implement `bind(env)`, which the evaluation harness
calls before each episode. Select one with `norman evaluate --controller <name>`.

| Name | Class | Uses | Intended task |
|---|---|---|---|
| `pid` | `PIDController` | observation only | point, axial |
| `tavg` | `TavgController` | observation only | plant |
| `mpc` | `MPCController` | full plant state and model | point, plant |
| `sac` | `SACAgent` | observation only | any |
| `hold` | `HoldController` | nothing | reference |

`--shield` wraps any of them in the one-step safety shield.

## PID (`pid`)

Rods follow the power error. With $e = P^{dem}_{t+1} - P_t$, its integral $I$ and the
preview slope $s = (P^{dem}_{t+15} - P^{dem}_{t+1})/14$, the controller asks for a
reactivity change $\Delta\rho = \bar\alpha_P(k_p e + k_i I + s)$ and converts it into a
rod displacement through the local differential worth of the S-curve. A 0.2% deadband
limits rod wear. A slow boron loop dilutes or borates whenever the bank leaves its
band around 25% insertion, so the rods keep margin in both directions.

## T_avg control (`tavg`)

Modelled on PWR rod control. The rod demand combines the temperature error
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
  model with 2 s inner steps.
- Objective: a sum of squared residuals for power tracking (or $T_{avg}$ error and
  turbine output on the plant task), soft penalties for ramp rate, overpower, steam
  pressure and rods leaving the 8–50% band, and a small cost on boron use.
- Solver: Gauss-Newton with finite-difference sensitivities and box constraints
  (`scipy.optimize.lsq_linear`), two iterations per plan with a backtracking line
  search. A prediction that fails to converge counts as a very costly plan.
- Information: the demand is known only through the same 60-minute preview the other
  controllers see. Beyond it, the forecast holds the last previewed value.

The MPC reads the full plant state and uses the plant's own equations as its model,
so it is an upper-bound reference for model-based control, not a deployable design.
On the axial task it plans with the point model and the current rod worth table; it
does not predict the power shape.

Planning only boron keeps the optimisation small and smooth (six variables). An
earlier version that planned rod positions as well was badly conditioned. Rods act
within seconds and saturate at their limits, so finite-difference gradients over a
4-hour horizon were unreliable. The supervisory structure is also how load-follow
planning is usually organised in practice: the rods handle the fast response, and
anticipation is a boron-scheduling problem.

## Soft Actor-Critic (`sac`)

Model-free reinforcement learning with a tanh-squashed Gaussian policy, twin critics
and automatic entropy tuning (`norman train`). The released checkpoint
(`models/sac_baseline.pt`) was trained on the point task before the flux
recalibration and is kept as a reference point.

## Safety shield (`--shield`)

Runtime assurance in the Simplex style. Before each step, the proposed action is
simulated for one control interval on a copy of the plant. If the prediction breaks a
limit, the shield tries scaled-down versions of the action (0.5, 0.25, 0.1), then the
fallback controller's action, then holding still, and applies the least severe one.
Interventions are counted in the results.
