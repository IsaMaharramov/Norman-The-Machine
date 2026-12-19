# Changelog

## 2.0.0 (2026-12-19)

Axial core, steam generators and turbine, a small modular reactor preset, model
predictive control, constant axial offset control, constrained reinforcement learning
and a margin for the safety shield, with the coupled plant and the MPC's predictions
in C++.

### Added
- 1-D axial core (`core="axial"`, `Norman/AxialLoadFollow-v1`): 40 nodes with local
  temperatures and I/Xe/Pm/Sm, one-group diffusion eigenvalue shape solved by
  Sturm-sequence bisection, quasi-static coupling to point kinetics, rods entering from
  the top, and upward coolant heating. It reproduces axial xenon oscillations with a
  25 h period and an emergent, skewed S-shaped rod worth curve.
- Independent Python reference for the axial core (LAPACK eigensolver, exact matrix
  exponential for the poisons).
- Quasi-static coupling every 5 s inside each 60 s control step. Local temperatures
  carry the point model's thermal lag, and a live rod worth table is computed from the
  current flux shape. A convergence study shows first-order accuracy, about 1% of
  power at 5 s.
- Optional tabulated rod worth in the point model (`rod_worth_table`).
- Steam generators and turbine (`secondary=True`, `Norman/PlantLoadFollow-v1`): hot
  leg, steam-generator primary and secondary nodes, cold leg, and a turbine whose
  output is limited by steam pressure. Steam pressure comes from the IAPWS-IF97
  saturation line and slides from 7.66 MPa at no load to 6.91 MPa at full load.
- T_avg program, steam-pressure limits, plant observations and metrics, and a
  Westinghouse-style T_avg rod controller (`--controller tavg`).
- `--plant` option for `norman evaluate`, `run` and `train`; plant episode plots.
- Supervisory model predictive controller (`--controller mpc`): plans boron over a
  4-hour horizon by Gauss-Newton on closed-loop simulations, with the PID or T_avg
  controller moving the rods. Controllers can implement `bind(env)` to read the plant.
- `docs/CONTROLLERS.md` describing every reference controller, with the training
  protocol and the full hyperparameter table of the learned ones.
- Constrained reinforcement-learning baselines: Lagrangian SAC (`sac-lag`) with a cost
  critic, and PPO with an optional Lagrangian (`ppo`, `ppo-lag`) with separate reward
  and cost value networks. The multiplier follows an Adam-normalized dual ascent on a
  daily budget of violation minutes, and a trip counts against the budget for every
  remaining minute of the day.
- `norman train --algo {sac,sac-lag,ppo,ppo-lag}` with `--cost-limit`, `--hidden`,
  `--threads` and `--eval-hours`. Checkpoints record their algorithm, and
  `norman evaluate --controller <algo> --checkpoint <file>` loads any of them.
- `norman train --resume <dir>` continues an interrupted run. At every validation the
  run writes `resume.pt`: networks, optimizer states, the replay buffer or partial
  rollout, the multiplier, and the random number generator states. A resumed run
  gives the same log and weights as one that was never interrupted, and
  `--episodes` extends a finished run.
- A test that pins the full-power trip margin: one minute of rod withdrawal at 12%,
  17% or 25% of maximum speed (beginning, middle, end of cycle) separates holding from
  tripping. `docs/BENCHMARK.md` explains why the margin grows over the cycle.
- Axial-offset (ΔI band) operating limit, four axial observations, and axial metrics
  (ΔI deviation, peaking, xenon offset swing).
- `--core axial` option for `norman evaluate`, `run` and `train`; axial episode plots
  with power and xenon heat maps.
- Research paper in `paper/` describing the model, its verification and the baselines.
- Released checkpoints for all four learned agents (`models/`, seed 0, with training
  logs and settings) and their results with and without the shield. The SAC baseline
  was retrained on the current plant; the old checkpoint predated the flux
  recalibration. Per-seed results for the three training seeds are in
  `results/seeds/`, and the README and paper compare selection at middle of cycle with
  selection in all three cycle states on the same runs.
- Small modular reactor preset (`design="SMR"`, `Norman/SMRLoadFollow-v1`,
  `--design SMR` for `norman evaluate`, `norman run` and `norman train`): a 160 MWt
  integral PWR with the cold and hot leg temperatures and the flow published for the
  NuScale module. Heat capacities, fuel temperature and flux are scaled from the PWR
  preset by fuel rod length and linear heat rate; kinetics and feedback coefficients
  are the PWR's. The fuel temperature limit keeps the PWR's relative margin (478 °C).
  The preset runs on the point and axial tasks; the plant task rejects it. Results for
  PID, MPC, PID + shield and Hold are in `results/smr_*.json`, and `docs/MODEL.md`
  lists every value with its source.
- Natural-circulation coolant flow (`flow_exponent`, 0.5 in the SMR preset): the flow
  follows the core temperature rise through a quasi-static momentum balance, so at
  steady state it scales with the cube root of power. The T_avg reference, the
  equilibrium state and the analytic Jacobian follow it in both backends. Pumped flow
  stays the default, and every PWR result is unchanged. The SMR results were
  regenerated with it: near full power the module now has less feedback and trips at
  a lower rod speed, but it needs less reactivity to return from half power, and the
  PID's fast-ramp RMSE falls from 1.27% to 1.01%.
- An estimate of the natural-circulation loop dynamics in `docs/MODEL.md` and the
  paper, from the MASLWR loop geometry in Ishii et al. (2016) and the dynamic analogue
  of Farawila et al. (2015): the flow mode has a period of 10 to 16 s and a decay
  ratio of 0.19, and during a load ramp the flow lags its quasi-static value by 3 to
  5 s.
- Wheel builds (`.github/workflows/wheels.yml`): cibuildwheel builds wheels for
  CPython 3.10 to 3.14 on Linux x86_64, Windows and macOS, runs the test suite against
  each one, and publishes them with the sdist to PyPI when a GitHub release is
  published. The sdist leaves out the paper, results, checkpoints, figures and the
  legacy code. CONTRIBUTING describes the release steps.
- The SMR preset on the axial core (`Norman/SMRAxialLoadFollow-v1`, `--design SMR
  --core axial`): a 2.0 m core with the other axial parameters unchanged. The axial
  core takes the natural-circulation coolant rise from the point model
  (`ReactorParams.coolant_rise`), so its outlet temperature matches the heat balance
  at every power. Its first axial harmonic is 3142 pcm subcritical against 1009 pcm in
  the PWR, and a rod pulse that sets off 25 h xenon oscillations in the PWR moves the
  SMR's axial offset an eighth as far and settles after one small overshoot. With the
  PID, ΔI leaves its band in 5% of all minutes against 39% in the PWR, mostly at end
  of cycle. Results for PID, PID + shield and Hold are in `results/smr_axial_*.json`.
- Constant axial offset control (`--controller caoc`), the classical baseline for the
  axial task: the PID's power loop with a bank reference that follows the ΔI error, so
  boron carries the reactivity while the bank holds the power shape. Rod moves are sized
  with a rod worth estimated from the axial offset instead of the PID's fixed S-curve.
  ΔI leaves its band in 0.9% of all minutes on the PWR and 0.3% on the SMR, only on
  `fast_ramp`, for about twice the PID's boron on the PWR. Results with and without the
  shield are in `results/axial_caoc*.json` and `results/smr_axial_caoc*.json`.
- The safety shield can predict with a model of its own that is wrong by a chosen amount
  (`SafetyShield(model_error=...)`, `norman evaluate --shield-model-error`), and keep a
  margin to the overpower and ramp-rate limits (`margin`, `--shield-margin`). On
  `fast_ramp`, errors of up to 10% let 0.7 to 4.3 minutes a day above the ramp-rate
  limit on the point and axial cores, and a margin of half a point of full power brings
  that down to 0.1 or less. `docs/CONTROLLERS.md` has the study and `results/margin/`
  its results. The defaults are an exact model and no margin, as before.
- `follow(plant)` on the reactor and the axial plant: a model takes over the state and
  the reactivity of another plant.
- Native tests of the C++ core in `cpp/tests`, built with
  `cmake -DNORMAN_BUILD_TESTS=ON`. CI runs them with the address and undefined-behavior
  sanitizers.

### Fixed
- `ReactorParams.validate` accepted temperatures in the wrong order, because a chained
  comparison only caught a fully reversed ordering. It now requires fuel above coolant
  above inlet, as the C++ core does.
- `norman evaluate` wrote no results file on Windows consoles when the table contained
  non-ASCII characters. Results are now written first and the table header is ASCII.
- Validation during `norman train --plant` ran on the point task.
- Training selected checkpoints on seed 0, which is also a benchmark seed. Validation
  now uses seed 1000.
- SAC drew a random action sample even when acting deterministically, so every
  validation advanced the random number generator and changed the rest of the
  training run. Deterministic actions no longer draw random numbers, and a test checks
  for all four agents that validation does not change training. Evaluation results
  were not affected.
- The orphan table header above the point-task results in the README.
- The README still described the example proportional controller with numbers from
  before the flux recalibration. It now says what the example does today: with rods
  only it falls into the xenon pit after the power reduction, and at ten times the gain
  it is unstable and trips the reactor.

### Changed
- The tracking penalty no longer saturates at 5% error. It stays quadratic inside the
  band and grows logarithmically outside it, as 1 + 2 ln|x|, with a continuous
  slope at the edge. The clipped penalty made a shutdown cost the same as any error
  above 5%, and learned agents settled on shutting down. A trip is now scored as no
  power for the rest of the day. The tracking and safety metrics of the classical
  baselines are unchanged; their results files were regenerated because they also
  store the episode return, and the point-task files now include the
  `viol_steam_pressure` count like the other tasks.
- In the `random` training scenario 40% of the holds are now at full power. Before,
  hold levels were uniform between 50% and 100%, so agents almost never practiced
  full power, where the trip margin is smallest, and tripped there in validation.
- Training validates on the four benchmark scenarios in all three cycle states (12
  days, seed 1000) instead of at middle of cycle only. Checkpoints selected at middle of
  cycle tripped at the other cycle states, where the trip margin is different.
  `--eval-cycles` chooses the cycle states, and `--eval-cycles MOC` gives the old
  selection. The selection score now uses violation steps per day, so on the old four
  days it is the same as before.
- The safety shield acts on a trip and on the limits that the next minute decides
  (overpower, ramp rate, fuel temperature, steam pressure), and no longer on the ΔI
  band. Protecting the band minute by minute held the rods still on the axial
  `fast_ramp`, and with `caoc` power fell up to 40% behind demand. The shield still ends
  the ramp-rate and overpower violations there, and the RMSE falls from 5.35% to 0.86%
  with `caoc` and from 2.86% to 0.89% with the PID. `SafetyShield(protected=...)`
  chooses the limits.
- The safety shield scales an unsafe action down in steps of a tenth instead of trying
  50%, 25% and 10% of it. When every option breaks a limit, it takes the one that breaks
  the fewest, and between equals the one with the best predicted reward. Before, the
  first of the equals won, and on a randomized SMR plant the PID could drop 36% of full
  power in one minute to avoid a peak of 105.1%. On `fast_ramp` the RMSE on the axial
  core falls from 0.86% to 0.78% with `caoc` and the PID's worst error from 10% to 7%;
  on the plant task the T_avg controller breaks a limit for 1.0 minutes a day instead of
  1.7. The RMSE on the SMR point task rises from 0.95% to 0.98%, and the learned agents
  hardly change. All results with the shield were regenerated.
- `LoadFollowEnv.peek` also returns the reward of the predicted step.
- The coupling loop of the axial plant and the predictions of the MPC run in C++. The
  results do not change. The MPC computes its sensitivities on parallel threads and
  plans more than twice as fast, and it now needs the compiled extension.
  `make_axial_plant` creates the axial plant, and `PythonAxialPlant` is the reference
  version of the loop.
- The C++ core solves each Newton system in two parts: the precursors and the I-Xe and
  Pm-Sm chains, which are coupled to the rest only through power, are eliminated first,
  and the remaining 3 equations (7 with steam generators) are solved directly. One
  simulated minute runs about six times faster on the point core and three and a half
  times faster with steam generators. A day with the PID takes 0.24 s instead of 1.2 s,
  and with the MPC 10 s instead of 58 s. The classical and learned results change only
  in the last digits. The MPC's plans depend on rounding, so its results moved within
  their spread, which `docs/CONTROLLERS.md` now reports. All results were regenerated.
- When `LoadFollowEnv.step` gets the action that the last `peek` on the plant predicted,
  it keeps that prediction as the next state instead of simulating the minute again.
  The shield therefore no longer doubles the run time: a shielded `caoc` day on the
  axial task takes 1.7 s instead of 3.2 s. The results are identical.
- Learned agents use two hidden layers of 128 units (was 256).
- `norman train` defaults to the training protocol of the baselines: 250 episodes for
  the SAC agents and 750 for PPO (was 300 for all).
- `norman train --scenario` and `--cycle` accept only known names, like `norman evaluate`.
- Core-average thermal flux raised from 3e13 to 5e13 n/cm²/s. Equilibrium xenon worth
  rises from 2160 to 2360 pcm, closer to real PWRs, and the axial oscillation period
  reaches the 25 h characteristic of large PWRs. All baseline results were regenerated.
- `norman.__version__` is read from the installed package metadata, so the version is
  set in `pyproject.toml` only.
- README links and figures use absolute GitHub URLs, so they also work on PyPI.

## 1.0.0 (2026-11-11)

Complete rebuild as a benchmark.

### Added
- C++17 plant core: six-group point kinetics, fuel and coolant temperature feedback,
  I-135/Xe-135 and Pm-149/Sm-149 with reactivity worth, S-curve rod bank, soluble boron,
  L-stable SDIRK2 integrator with analytic Jacobian.
- Pure-Python SciPy Radau backend used as the independent reference.
- `Norman/LoadFollow-v1` Gymnasium environment with four demand scenarios, BOC/MOC/EOC
  presets, domain randomization, per-step safety cost and reactor trip.
- PID baseline, Simplex safety shield, Soft Actor-Critic agent.
- `norman` command with `evaluate`, `run` and `train` subcommands.
- Trained SAC baseline checkpoint (`models/sac_baseline.pt`) and its benchmark results.
- Verification test suite, model and benchmark specifications, Docker image, CI.

### Moved
- The v0 simulator (`core/`, `envs/`, `agent/`, `scripts/`, `train.py`, `test.py`) and
  its checkpoint now live in `legacy/v0/`. They are not compatible with the new model.

## 0.x

Original prototype: iodine–xenon equations coupled to SAC.
