# Plant model

Norman simulates a generic 3 GWth four-loop pressurized water reactor (PWR) with a
reduced-order model: point kinetics for the fast dynamics and, optionally, a 1-D axial
core for the power shape and xenon redistribution. A second design preset describes a
160 MWt integral small modular reactor (SMR), see
[Design presets](#design-presets-designsmr). The model is built to be transparent and
verifiable: every equation is listed here, every parameter has a source or a stated
rationale, and the test suite checks the numerics against analytic solutions.

> Scope. This is a control-research model, not a licensing or safety-analysis
> code. It has been *verified* (the equations are solved correctly) but not
> *validated* against plant data. Do not use it to make decisions about a real plant.

## State

| # | Symbol | Meaning | Normalization |
|---|---|---|---|
| 0 | $n$ | fission power | fraction of rated power |
| 1–6 | $c_i$ | delayed-neutron precursors, 6 groups | $c_i = n$ at equilibrium |
| 7 | $T_f$ | average fuel temperature | °C |
| 8 | $T_c$ | average coolant (moderator) temperature | °C |
| 9 | $I$ | iodine-135 | fraction of full-power equilibrium |
| 10 | $X$ | xenon-135 | fraction of full-power equilibrium |
| 11 | $P_m$ | promethium-149 | fraction of full-power equilibrium |
| 12 | $S_m$ | samarium-149 | fraction of full-power equilibrium |

Actuator states: control-rod bank insertion $z \in [0,1]$ (0 = fully withdrawn) and
soluble boron concentration $B$ (ppm).

## Equations

### Point kinetics, six delayed groups

$$\frac{dn}{dt} = \frac{\rho - \beta}{\Lambda}\,n + \sum_{i=1}^{6}\frac{\beta_i}{\Lambda}\,c_i + S
\qquad
\frac{dc_i}{dt} = \lambda_i\,(n - c_i)$$

The precursors are scaled ($c_i \equiv \Lambda\lambda_i C_i/\beta_i$) so that all states
are O(1), which keeps the implicit solver well-conditioned. $S$ is a small intrinsic
neutron source. It keeps a deeply subcritical core at a physical, positive power level,
as in a real reactor.

### Lumped thermal-hydraulics (fuel and coolant nodes)

$$C_f\frac{dT_f}{dt} = f_f P_0 n - hA\,(T_f - T_c)$$

$$C_c\frac{dT_c}{dt} = (1-f_f) P_0 n + hA\,(T_f - T_c) - 2\dot m c_p\,(T_c - T_{in})$$

$hA$ and $\dot m c_p$ come from the nominal full-power temperatures, so the
full-power steady state is exactly $T_f = T_{f,0}$, $T_c = T_{c,0}$.

With pumped flow, the default, $\dot m c_p$ is constant. A design cooled by natural
circulation sets a flow exponent $k > 0$ (`flow_exponent`), and the flow then follows
the core temperature rise:

$$\dot m c_p = (\dot m c_p)_0\, x^{k}, \qquad x = \max\left(\frac{T_c - T_{in}}{T_{c,0} - T_{in}},\ 0.05\right)$$

This is the quasi-static momentum balance of a single-phase loop. The buoyancy head
grows with the density difference between the riser and the downcomer, so with the core
temperature rise, and the loop losses grow with the square of the flow; together they
give $k = 1/2$. At steady state the heat balance then makes the flow proportional to the
cube root of power and the core temperature rise proportional to $P^{2/3}$ (Farawila et
al., 2015). The floor at 5% of the nominal rise keeps the flow positive near zero power.

### Fission-product poisons

With $\varphi = n\,\varphi_0$, the normalized iodine–xenon and promethium–samarium chains are

$$\frac{dI}{dt} = \lambda_I (n - I)$$

$$\frac{dX}{dt} = \frac{\gamma_X}{\gamma}(\lambda_X + \sigma_X\varphi_0)\,n + \frac{\gamma_I}{\gamma}(\lambda_X + \sigma_X\varphi_0)\,I - (\lambda_X + \sigma_X\varphi_0 n)\,X$$

$$\frac{dP_m}{dt} = \lambda_{Pm}(n - P_m)
\qquad
\frac{dS_m}{dt} = \sigma_{Sm}\varphi_0\,(P_m - n\,S_m)$$

with $\gamma = \gamma_I + \gamma_X$. These follow from the usual number-density equations
divided by their full-power equilibrium values. The macroscopic fission cross-section
cancels out.

### Reactivity

$$\rho = \rho_{bias} + \rho_{rod}(z) + \alpha_B B + \alpha_f (T_f - T_{f,0}) + \alpha_m (T_c - T_{c,0}) - w_X X - w_{Sm} S_m$$

- Rod bank integral worth follows the standard S-curve:
  $\rho_{rod}(z) = -W\left(z - \frac{\sin 2\pi z}{2\pi}\right)$.
- Equilibrium poison worths come from the fission yields:
  $w_X = \frac{\gamma}{\nu}\frac{\sigma_X\varphi_0}{\lambda_X + \sigma_X\varphi_0}$ (≈ 2360 pcm) and
  $w_{Sm} = \gamma_{Pm}/\nu$ (≈ 465 pcm).
- $\rho_{bias}$ represents the fuel's excess reactivity. At every reset it is solved
  so that the chosen initial state is exactly critical (a critical-boron search).

### Actuators

Rods move at most $v_{max}$ = 1/180 of full stroke per second (full stroke in 3 min).
Boron changes at most 3 ppm/min by dilution or boration and cannot go below 0 ppm.
That floor is why end-of-cycle load following is hard: there is almost no boron left
to dilute.

## Parameters (MOC defaults)

| Parameter | Value | Source / rationale |
|---|---|---|
| Delayed-group fractions $\beta_i/\beta$ | 0.033, 0.219, 0.196, 0.395, 0.115, 0.042 | Keepin (1965), U-235 thermal fission |
| Group decay constants $\lambda_i$ | 0.0124, 0.0305, 0.111, 0.301, 1.14, 3.01 s⁻¹ | Keepin (1965) |
| $\beta$ (BOC / MOC / EOC) | 0.0065 / 0.0058 / 0.0052 | Falls with Pu-239 build-up; typical PWR range |
| $\Lambda$ (BOC / MOC / EOC) | 22 / 20 / 17 µs | Typical LWR prompt generation time |
| Rated thermal power $P_0$ | 3000 MW | Generic four-loop PWR |
| $T_{in}$, $T_{c,0}$, $T_{f,0}$ | 292, 308, 650 °C | Typical cold-leg, core-average coolant, volume-average fuel |
| Fuel power fraction $f_f$ | 0.974 | Fraction of fission energy deposited in fuel |
| Fuel heat capacity $C_f$ | 4.27e7 J/K | ≈ 100 t UO₂; gives a fuel time constant of ≈ 5 s |
| Coolant heat capacity $C_c$ | 1.2e8 J/K | In-core water inventory; ≈ 0.6 s core transit |
| Doppler $\alpha_f$ (BOC / MOC / EOC) | −2.2 / −2.5 / −2.9 pcm/K | Typical PWR range |
| Moderator $\alpha_m$ (BOC / MOC / EOC) | −12 / −25 / −45 pcm/K | Becomes more negative as boron falls |
| Boron worth $\alpha_B$ (BOC / MOC / EOC) | −7 / −8 / −9 pcm/ppm | Typical PWR range |
| Initial boron (BOC / MOC / EOC) | 1200 / 650 / 40 ppm | Representative let-down curve |
| Control-bank worth $W$ | 2500 pcm | Combined control banks used for manoeuvring |
| Nominal thermal flux $\varphi_0$ | 5e13 n/cm²/s | Core-average thermal flux; gives an equilibrium xenon worth of 2360 pcm and a 25 h axial xenon oscillation period |
| $\gamma_I$, $\gamma_X$, $\gamma_{Pm}$ | 0.0639, 0.00237, 0.0113 | Lamarsh & Baratta |
| $\lambda_I$, $\lambda_X$, $\lambda_{Pm}$ | 2.87e-5, 2.09e-5, 3.63e-6 s⁻¹ | Lamarsh & Baratta |
| $\sigma_X$, $\sigma_{Sm}$ | 2.65e6 b, 4.08e4 b | 2200 m/s values |
| $\nu$ | 2.43 | U-235 thermal fission |
| Neutron source $S$ | 5e-7 s⁻¹ | Puts a −1000 pcm subcritical core near 1e-9 of rated power |

All values are representative open-literature numbers, not data for any specific plant.
`norman.physics.params.sample_cycle` draws a cycle state and perturbs the feedback
coefficients, rod worth and generation time by ±10%, to test controller robustness.

## Design presets (`design="SMR"`)

`design="PWR"`, the default, is the plant described above. `design="SMR"` replaces the
plant-level parameters with those of a 160 MWt integral PWR cooled by natural
circulation: the NuScale power module of the US design certification. Its published
heat balance (Guo et al., 2022, Table 1, from the design certification application)
fixes power, temperatures and flow. The other values are scaled from the PWR preset,
so the two presets differ only where the designs differ. The PWR preset corresponds
to 193 assemblies of 264 rods with 3.66 m of fuel (186,500 m of rod, 102 t of UO₂,
15.7 kW/m at 3000 MW). The SMR has 37 such assemblies with 2.0 m of fuel (19,540 m of
rod, 10.7 t of UO₂, 8.0 kW/m at 160 MW).

| Parameter | PWR | SMR | Source / rationale (SMR) |
|---|---|---|---|
| Rated thermal power $P_0$ | 3000 MW | 160 MW | Design certification rating |
| $T_{in}$ | 292 °C | 258 °C | Published cold leg, 531 K |
| $T_{c,0}$ | 308 °C | 284 °C | Mean of the cold leg and the published hot leg, 583 K |
| Full-power flow capacity $(\dot m c_p)_0$ | 9.4e7 W/K | 3.08e6 W/K | Follows from $P_0$ and the 52 K rise; equals the published 587 kg/s at $c_p$ = 5.24 kJ/kg/K |
| Flow exponent $k$ | 0 (pumped) | 0.5 | Natural circulation: buoyancy balanced by losses that grow with the square of the flow |
| $T_{f,0}$ | 650 °C | 458 °C | Fuel-to-coolant rise scaled by the linear heat rate (×0.509) |
| $C_f$ | 4.27e7 J/K | 4.47e6 J/K | Scaled by rod length (×0.105); keeps the 5 s fuel time constant of the same rod |
| $C_c$ | 1.2e8 J/K | 1.26e7 J/K | Scaled by rod length; core transit about three times slower than in the PWR |
| Nominal thermal flux $\varphi_0$ | 5e13 n/cm²/s | 2.55e13 n/cm²/s | Scaled by the linear heat rate: same fuel, so the flux follows power per unit of fuel |
| Full-load steam saturation | 285 °C | 241.7 °C | Saturation at the published 3.45 MPa steam pressure |
| Fuel temperature limit | 690 °C | 478 °C | Same margin relative to the full-power fuel-to-coolant rise (112%) |

Kinetics, feedback coefficients, cycle states, the rod bank and the boron system keep
their PWR values. The module burns the same 17 × 17 UO₂ fuel, and no public source
gives its coefficients for each cycle state.

Two differences matter for load following. Both are checked by the tests.

- Smaller xenon transients. At half the PWR flux, the equilibrium xenon worth is
  2080 pcm instead of 2360 pcm, and the extra xenon after a shutdown from full power
  peaks at 1570 pcm after 8.2 h, against 3920 pcm after 9.5 h in the PWR.
- Less margin to a trip in every cycle state. At the lower linear heat rate the fuel
  heats less per unit of power, so the Doppler power defect is about half of the PWR's
  (−440 against −790 pcm from zero to full power at BOC). The larger coolant
  temperature rise makes up for part of it: the total power defect from zero to full
  power is −750 against −980 pcm at BOC, −1150 against −1300 at MOC, and about −1750
  in both at EOC. Natural circulation leaves these totals unchanged but shifts feedback
  toward low power. The flow rises with the core temperature, so near full power the
  coolant heats by only two thirds as much per unit of power as with pumped flow, and
  the power coefficient there is −6.3, −9.1 and −13.3 pcm/% (BOC, MOC, EOC) against
  −9.8, −13.0 and −17.6 pcm/% in the PWR. From full power, one minute of rod
  withdrawal trips the SMR at 7.8, 11.1 and 16.8% of maximum speed, against 12.3, 16.6
  and 24.7% for the PWR. With pumped flow the SMR would trip at 9.2, 14.2 and 24.0%.

The natural-circulation flow is quasi-static:
it follows the core temperature at once, without the inertia of the loop or the delay
while warmer water fills the riser, so the model cannot show the flow oscillations whose
stability Farawila et al. (2015) analyze. Their dynamic analogue,
$I\,\dot m = g L \beta Q / (c_p\, m(t-\tau)) - \xi m^2$ with $\tau = M_{riser}/2m$,
shows how much this leaves out. Ishii et al. (2016) give the loop of MASLWR, the
NuScale prototype, section by section: a loop inertia $I = \sum L/A$ of 18.7 m⁻¹, a
riser of 6.6 m³ that holds 4.6 t of water, and 7.7 m between the thermal centers of
core and steam generator. With these values a flow disturbance at full power
oscillates with a period of 9.5 s and a decay ratio of 0.19, and it dies out within
about 30 s. At 20% power the period is 16 s and the decay ratio is the same, because
the riser delay and the loop's own response time both scale as $P^{-1/3}$. During a
load ramp the flow lags its quasi-static value by 3.2 s at full power and 5.4 s at 20%
power. Load changes take minutes, so the quasi-static flow is adequate for load
following, though not for transients of a few seconds.

The exponent assumes losses that grow with the square of the flow, as form losses do;
if wall friction with a Blasius factor dominated instead, the steady flow would scale
as $P^{0.364}$ (Vijayan et al., 2008), about 2% less at half power. The helical-coil
once-through steam generators and their superheated steam are not modeled, so the
plant task uses the PWR only. The SMR's axial core is described in
[The SMR on the axial core](#the-smr-on-the-axial-core).

## Axial core (`core="axial"`)

The point model knows how much power the core makes, not *where*. The axial model
adds the spatial dimension that matters most for load following: the 3.66 m core
height, along which xenon can redistribute and drive slow axial xenon
oscillations.

### Method: quasi-static shape + point amplitude

The core is split into $N = 40$ axial nodes. Each node $i$ carries its own fuel and
coolant temperature and its own I-135, Xe-135, Pm-149 and Sm-149 inventories. Power is
factorized as $P_i(t) = n(t)\,\psi_i(t)$:

- Amplitude $n(t)$: the existing point-kinetics model, with its 6 delayed groups
  and dynamic thermal feedback on 0.25 s steps.
- Shape $\psi_i$: recomputed every coupling interval (5 s) from a one-group 1-D
  diffusion eigenvalue problem, with all slow axial physics folded into the local
  reactivity.

$$-M^2\frac{d^2\phi}{dz^2} + \phi = \frac{1}{k}\,\frac{k_{\infty,0}}{1 - \rho_i}\,\phi$$

$$\rho_i = b + \tau\left(\tfrac{z_i}{H} - \tfrac12\right) - W\,c_i + \alpha_B B + \alpha_f (T_{f,i} - T_{f,0}) + \alpha_m (T_{c,i} - T_{c,0}) - w_X X_i - w_{Sm} S_{m,i}$$

- $c_i$ is the fraction of node $i$ covered by the rod bank, which enters from the
  top. With a uniform absorber per covered node, the S-shaped integral rod worth
  curve is no longer an input. It emerges from the flux shape: small at both ends,
  steepest mid-core, totalling $W$.
- Coolant heats as it flows up. The inlet of each node is the outlet of the node
  below, so the moderator is coldest at the bottom. Local temperatures are the point
  model's *current, lagged* core-average temperatures distributed by the flux shape:
  the coolant rise uses the thermal power $n_c = (T_c - T_{in})/(T_{c,0} - T_{in})$
  and the fuel-to-coolant difference uses $n_f = (T_f - T_c)/(T_{f,0} - T_{c,0})$. At
  steady state $n_f = n$, and $n_c = n$ with pumped flow. With natural circulation
  $n_c = n^{1/(1+k)}$, the steady coolant rise of the point model, so the local
  temperatures follow the same flow model. In a transient, the spatial model sees the
  same thermal lag as the amplitude (see the coupling section for why this matters).
- Local poisons follow the point-model equations driven by local flux
  $n\,\psi_i\,\varphi_0$. They are integrated across the step with exact exponentials
  (I, Pm) and the trapezoidal rule (Xe, Sm).
- $k_{\infty,0}$ is set so that $\rho_i \equiv 0$ gives $k = 1$. For a uniform $\rho$
  the global reactivity is exactly $\rho$ (tested).
- Burnup tilt $\tau$. Fresh, uniform fuel would put the power strongly at the
  bottom, because the coolant is coldest there. Real cores are flattened by their
  burnup distribution. A linear reactivity tilt $\tau$ stands in for that. It is
  calibrated once per episode so that the full-power equilibrium axial offset equals a
  design value (−3%). The uniform bias $b$ is then solved for criticality, as in the
  point model.

### Coupling

Each 60 s control step is split into coupling intervals of $\Delta t_c$ = 5 s. In each
interval the point model integrates the fast dynamics, the axial poisons advance, and
the shape is re-solved. The eigenvalue reactivity $\rho_{eig}$ then replaces the point
model's reactivity through a correction to its bias,
$\Delta\rho = \rho_{eig} - \rho_{point}$. Two design decisions make this coupling
stable and accurate. Both were found by testing, not assumed.

1. Live rod worth. Inside an interval the rods keep moving, at up to a third of
   the stroke per minute. Their real worth depends on the flux shape: with power
   piled at the top, the top of the stroke is worth far more than the textbook
   S-curve says. At the start of every control step the axial core therefore computes
   the full integral rod worth curve for its current state (21 eigenvalue solves with
   frozen temperatures and poisons), and the point model uses that table inside the
   step. Without it, the correction absorbed rod-worth errors of up to 600 pcm as
   step-wise reactivity jumps, which drove a classical controller into a limit cycle
   and a spurious trip.
2. Lagged local temperatures. An earlier version made local temperatures follow
   local power instantly. That injects instantaneous power feedback, through the
   correction, into neutron kinetics that respond in milliseconds. Applied with a
   sampling delay, such a loop is unstable: an undisturbed reactor diverged at
   coupling intervals below 5 s. With local temperatures built from the point model's
   lagged thermal powers $n_c, n_f$, the plant holds equilibrium to 1e-9 at any
   interval from 60 s to 1 s (tested).

If the amplitude settles within an interval, the coupling maps a power error $e_k$ to
$e_{k+1} = (1 - a/b)\,e_k$, where $a$ and $b$ are the axial and point power
coefficients. It converges whenever $0 < a/b < 2$. Measured ratios are 1.22 / 1.20 /
1.20 (BOC / MOC / EOC). The axial coefficient is larger because flux-squared weighting
emphasizes the hot, peaked mid-core.

Convergence. Replaying the same full-day action sequences with coupling intervals
of 60, 20, 10 and 5 s against a 2.5 s reference shows first-order convergence: the
error halves with the interval. At 5 s the worst deviation over the most violent
scenario (`fast_ramp`) is about 1% of rated power and 0.3% in axial offset. At 60 s
it reaches 12–18% of power, which is why the default is 5 s
(`make_axial_plant(coupling_interval=...)`, `LoadFollowEnv(coupling_interval=...)`).

With the default backend the coupling loop runs in C++ (`cpp/src/plant.cpp`).
`PythonAxialPlant` in `src/norman/physics/plant.py` is the reference version of the same
loop, and a test compares the two.

### Discretization and eigensolver

Finite volumes of height $h = H/N$, with a Robin condition $\phi'/\phi = 1/\delta$ at
both core faces ($\delta$ = 8 cm reflector savings). The generalized problem
$A\phi = \lambda F\phi$ is symmetrized to $F^{-1/2}AF^{-1/2}$, a symmetric tridiagonal
matrix. Its smallest eigenvalue is found by Sturm-sequence bisection, and the
eigenvector by shifted inverse iteration. The method is exact to round-off, needs no
initial guess, and takes about 60 µs per step in C++. The Python reference uses LAPACK
(`scipy.linalg.eigh_tridiagonal`) and an exact matrix exponential for the poisons, so
it shares no numerical method with the C++ core.

### Axial parameters

| Parameter | Value | Source / rationale |
|---|---|---|
| Active core height $H$ | 366 cm (SMR: 200 cm) | 12 ft, standard four-loop PWR; 2.0 m of fuel in the NuScale module |
| Nodes $N$ | 40 | 9.15 cm each (SMR: 5.0 cm); eigenvalue converges at 2nd order |
| Reflector savings $\delta$ | 8 cm | Typical light-water reflector |
| Migration area $M^2$ | 50 cm² | One-group $L^2 + \tau$ for a PWR lattice; sets axial stability |
| Design axial offset | −3% | Typical full-power target |

$H/M \approx 52$: the core is about 52 migration lengths tall. That is what makes
large PWRs vulnerable to axial xenon oscillations. A smaller $M^2$ or a higher flux
makes them less damped.

### Axial xenon stability

The standard test: perturb the power shape with a rod pulse, hold total power constant
with boron, and watch the axial offset. With the defaults:

| Cycle | Period | Decay ratio per cycle |
|---|---|---|
| BOC | 24.7 h | 0.30 |
| MOC | 25.2 h | 0.21 |
| EOC | 26.0 h | 0.13 |

The period sits in the 24–30 h range reported for large PWRs. The oscillations are
damped but last several cycles, so an uncontrolled load change visibly sloshes power
up and down the core. With $M^2$ = 40 cm² the decay ratio rises to 0.3–0.8, closer to
the stability limit. The environment accepts any `AxialParams`, so stability studies
are one argument away.

### Operating limit: ΔI band

PWRs following load keep $\Delta I = \text{AO} \times P$ within a band around its
target ([constant axial offset control](CONTROLLERS.md#constant-axial-offset-control-caoc)).
The axial environment adds an `axial_offset`
violation when $|\Delta I - \Delta I_{target}|$ exceeds 5% of rated power, with
$\Delta I_{target} = \text{AO}_{design} \times P$.

### The SMR on the axial core

With `design="SMR"` the axial core is 200 cm tall, the 2.0 m of fuel of the module.
Every other axial parameter keeps its PWR value, so the nodes are 5.0 cm each and the
design axial offset is −3%. The natural-circulation flow carries over through $n_c$,
and the outlet temperature matches the heat balance exactly at 50% and 100% power
(tested).

The short core is much stiffer against shape changes. A local perturbation excites
the higher modes, mainly the first harmonic, by an amount inversely proportional to
the harmonic's distance from the fundamental, and the same distance damps axial xenon
oscillations (Randall and St. John, 1958). In one-group diffusion it is

$$\Delta\rho_1 \approx \frac{3M^2\pi^2}{H_e^2}, \qquad H_e = H + 2\delta,$$

so with the fundamental critical the first harmonic is 3142 pcm subcritical in the
SMR, against 1009 pcm in the PWR. The tests check the eigenvalue gap of the discrete
operator against this formula to 1%. The SMR is $H/M \approx 28$ migration lengths
tall instead of 52. In the stability test at MOC, the rod pulse that displaces the
PWR's axial offset by 22 points moves the SMR's by 2.8. The SMR overshoots its final
offset once, by 0.8 point after 9 h, and settles. The PWR overshoots by 12.9 points
and still swings by 1.8 points two days later.

Load following shows the same difference. With the PID, ΔI leaves its band in 5% of
all minutes, against 39% in the PWR, and the peaking factor stays below 1.56. Most of
the remaining violations come at end of cycle, through the moderator coefficient. At
half power the coolant rise shrinks and the top of the core cools most, so with
$\alpha_m$ = −45 pcm/K the power shifts upward until ΔI leaves the band. With the MOC
coefficient of −25 pcm/K, the same end-of-cycle day stays in band.

## Steam generators and turbine (`secondary=True`)

With the secondary side enabled, grid demand no longer goes to the reactor. It goes
to the turbine, as in a real plant. The reactor follows through moderator-temperature
feedback, and the controller's job becomes holding the average coolant temperature on
its program and the steam pressure inside its limits.

### Loop equations

Four states are added: hot leg $T_h$, steam-generator primary side $T_p$, cold leg
$T_{cl}$ and secondary saturation temperature $T_s$. The core inlet is now the cold
leg, and the core outlet is $2T_c - T_{cl}$.

$$\tau_h\frac{dT_h}{dt} = 2T_c - T_{cl} - T_h
\qquad
\tau_{cl}\frac{dT_{cl}}{dt} = T_p - T_{cl}$$

$$C_p\frac{dT_p}{dt} = \dot m c_p\,(T_h - T_p) - UA\,(T_p - T_s)$$

$$C_s\frac{dT_s}{dt} = UA\,(T_p - T_s) - P_0\,\min\!\left(L,\; v_{max}\frac{p_{sat}(T_s)}{p_{sat}(T_{s,0})}\right)$$

$L$ is the turbine load demand. The turbine governor opens its valves to draw the
demanded steam, but only up to $v_{max}$ = 105% of the full-load opening. Steam flow
through the open valves is proportional to steam pressure. If pressure sags, the
turbine cannot deliver its load: this is the mechanism behind real "steam-starved"
load increases. Steam pressure comes from the IAPWS-IF97 region-4 saturation
equation, which the tests check against the standard's own verification table to
1e-9.

### T_avg program and sliding steam pressure

At equilibrium, $T_{avg} = T_{in} + 16\,\text{K} \times P$, the same core temperatures
as the fixed-inlet model, so all point- and axial-task results are unchanged. The cold
leg then stays at 292 °C at every load, and the steam-generator conductance
$UA = P_0 / (T_{cl} - T_{s,0})$ is set so that the full-load saturation temperature is
285 °C. Steam pressure therefore slides from 7.66 MPa at no load to 6.91 MPa at full
load. These are the typical ~1100 / ~1000 psia of a Westinghouse four-loop plant;
they come out of the equations, not out of inputs.

### Self-regulation

With rods and boron frozen, a load increase cools the steam generator, then the cold
leg, then the core. The negative temperature coefficients then raise reactor power
until it matches the turbine. The new steady state satisfies
$\alpha_f \Delta T_f + \alpha_m \Delta T_c = 0$, with $\Delta T_f = \Delta T_c + (T_{f,0} - T_{c,0})\Delta P$:

$$\Delta T_c = -\frac{\alpha_f (T_{f,0} - T_{c,0})}{\alpha_f + \alpha_m}\,\Delta P$$

The simulator reproduces this to 1e-4 K (test). For a larger step (90 → 100%) the
average temperature falls far enough that steam pressure drops to 6.45 MPa, and the
turbine settles at 98.8%. That shortfall is why plants need $T_{avg}$ control.

### Secondary parameters

| Parameter | Value | Source / rationale |
|---|---|---|
| Hot-leg and cold-leg transport times | 2 s, 3 s | Loop piping and plena |
| Steam-generator primary capacity $C_p$ | 7.0e8 J/K | Primary water in four SGs, about 7 s time constant |
| Steam-generator secondary capacity $C_s$ | 2.0e9 J/K | Secondary water inventory and metal |
| Full-load saturation temperature | 285 °C | 6.91 MPa steam pressure |
| Turbine valve limit $v_{max}$ | 1.05 | 5% margin above full-load opening |
| Steam pressure limits | 5.5 / 8.0 MPa | Low-pressure margin / relief valve setpoint |

## Numerical method

The system is stiff: prompt-neutron time constants are milliseconds, while xenon
evolves over tens of hours. The C++ core (`cpp/src/reactor.cpp`) integrates it with the
two-stage, L-stable, second-order SDIRK method of Alexander (1977), using full Newton
iterations and the analytic Jacobian. The precursors and the iodine–xenon and
promethium–samarium chains are coupled to the other equations only through power, so
each Newton system is solved by eliminating them first and then solving the remaining
3 equations (7 with the steam generators) by Gaussian elimination. The default inner
step is 0.25 s, and a step whose Newton iteration does not converge is halved
automatically. Rod and boron positions are integrated exactly inside each step,
including the moment they hit their limits. One simulated day at a 1-minute control
interval runs in about a quarter of a second on a laptop.

The pure-Python backend (`src/norman/physics/reference.py`) solves the same equations
with SciPy's Radau IIA (5th order, adaptive, rtol 1e-8). It shares no numerical code
with the C++ core, so the agreement between the two is a real check.

## Verification

`pytest` runs these checks, where they apply on both backends:

| Test | Reference |
|---|---|
| Equilibrium stays steady for one hour at 50% and 100% power, both designs | Exact steady state |
| Analytic Jacobian matches finite differences, pumped and natural-circulation flow | Central differences |
| C++ and Python right-hand sides agree, pumped and natural-circulation flow | Agreement to round-off |
| C++ SDIRK2 transient matches SciPy Radau over 30 min of random rod/boron moves, both designs | Difference < 1e-4 |
| Natural circulation: steady flow at 30, 50 and 100% power | Cube root of power, exact heat balance |
| Natural circulation: coolant heating per unit of power at full power | Two thirds of the pumped-flow value |
| Prompt jump after a 0.2$ step | $n_+/n_- = \beta/(\beta-\rho)$, within 1% |
| Stable period after +20 and +100 pcm steps | Root of the inhour equation, within 0.5% |
| Xenon after shutdown: whole curve, peak value and peak time | Closed-form Bateman solution, within 1% |
| Rod worth curve is monotonic with the right total | S-curve definition |
| Axial: uniform local reactivity gives exactly that global reactivity | Exact |
| Axial: fundamental mode matches the diffusion cosine | Analytic, within 2e-3 |
| Axial: leakage eigenvalue converges at 2nd order to the Robin-condition solution | $B\tan(BH/2) = 1/\delta$ |
| Axial: Sturm bisection matches LAPACK | Agreement to 1e-13 |
| Axial: C++ core matches the Python reference over 1 h of transient, both designs | Difference < 1e-5 |
| Axial: rod worth emerges as an S-curve with total $W$ | Within 2% |
| Axial: initialization hits the design offset and criticality; equilibrium is steady, both designs | Exact |
| Axial: xenon oscillation period after a rod pulse, BOC/MOC/EOC | 20–32 h, decaying |
| Axial: first-harmonic eigenvalue gap, both designs | $3M^2\pi^2/H_e^2$, within 1% |
| Axial: after the same rod pulse the SMR settles while the PWR oscillates | Offset swing after 12 h below 1 point, against above 10 |
| Axial: coolant energy balance at 60% and 100% power, and with natural circulation at 50% and 100% | Exact outlet temperature |
| Axial: coupling holds equilibrium at intervals of 60, 5 and 1 s | Steady to 1e-7 |
| Axial: coupling converges as the interval shrinks | Error < 2% at 5 s, decreasing |
| Axial: rod worth table, C++ vs Python | Agreement to 1e-12 |
| Axial: C++ coupling loop matches the Python loop over 1 h of random rod, boron and load moves | Difference < 1e-9 |
| Plant: IAPWS-IF97 saturation pressure, Python and C++ | IF97 verification table, 1e-8 |
| Plant: steady state on the T_avg program at 50% and 100% power | Exact, held for 30 min |
| Plant: energy balance core = steam generator = turbine | Exact |
| Plant: sliding steam pressure, 7.66 MPa no load to 6.91 MPa full load | IF97 |
| Plant: self-regulation after a load step with rods frozen | Analytic feedback balance, 1e-4 K |
| Plant: turbine output limited by steam pressure | Valve equation |
| Plant: C++ matches SciPy Radau over 30 min of random rod, boron and load moves | Difference < 1e-4 |
| Plant: load rejection without control lifts steam pressure above 8 MPa | Physical behavior |

The C++ core also has native tests in `cpp/tests`, which need no Python: the Jacobian
against central differences and its sparsity pattern, the residual of the Newton solve,
the second-order convergence of the integrator, the inhour equation, the closed-form
eigenvalues of a tridiagonal matrix, the heat balance of every axial node, steady
equilibrium of the coupled plant, and the planner of the MPC. CI builds them with the
address and undefined-behavior sanitizers. CONTRIBUTING.md has the commands.

## Known limitations

- One-group, one-dimensional shape. No radial dimension, no energy groups, and
  one lumped rod bank. Burnup appears only as a linear axial tilt calibrated to a
  design offset.
- Quasi-static shape. The shape is re-solved every 5 s with first-order coupling
  accuracy. That is accurate for xenon- and rod-driven shape changes, but not for
  sub-second spatial transients such as a rod ejection.
- Lumped secondary side. One steam generator node stands for four loops, with no
  level dynamics, no feedwater temperature changes and no pressurizer. The turbine is
  a valve model, not a stage-by-stage expansion.
- Single lumped rod bank. Real plants move several overlapping banks with
  step-wise motion and deadbands.
- Boron acts instantly in the core. Mixing and transport delays are ignored.
- Representative parameters. Coefficients describe a generic PWR, not a specific
  core design or burnup state.
- SMR preset. Quasi-static natural-circulation flow (no loop inertia or riser delay,
  so no flow oscillations; in the real loop they die out within 30 to 45 s), PWR
  feedback coefficients, and on the axial core the PWR's migration area, reflector
  savings and burnup tilt. There is no once-through steam generator, so it does not
  run on the plant task.

## References

- G. R. Keepin, *Physics of Nuclear Kinetics*, Addison-Wesley, 1965.
- J. R. Lamarsh, A. J. Baratta, *Introduction to Nuclear Engineering*, 3rd ed., Prentice Hall, 2001.
- J. J. Duderstadt, L. J. Hamilton, *Nuclear Reactor Analysis*, Wiley, 1976.
- D. L. Hetrick, *Dynamics of Nuclear Reactors*, University of Chicago Press, 1971.
- R. Alexander, "Diagonally implicit Runge–Kutta methods for stiff ODEs", *SIAM J. Numer. Anal.* 14(6), 1977.
- OECD/NEA, *Technical and Economic Aspects of Load Following with Nuclear Power Plants*, 2011.
- European Utility Requirements for LWR Nuclear Power Plants (EUR), manoeuvrability requirements.
- Z. Guo, S. Xiao, K. Y. Chung, "Steady-state thermal hydraulic modelling and turbine trip transient simulation of the NuScale integral pressurised water reactor using the ASTEC code", *Front. Energy Res.* 10:1036142, 2022, doi:10.3389/fenrg.2022.1036142.
- NuScale Power, LLC, *NuScale Standard Plant Design Certification Application*, Chapter 4: Reactor, U.S. NRC, 2020.
- D. Randall, D. S. St. John, "Xenon spatial oscillations", *Nucleonics* 16(3), 82–86, 1958.
- Y. M. Farawila, D. R. Todd, M. J. Ades, "Analytical stability analogue for a single-phase natural circulation loop", *Proc. NURETH-16*, Chicago, 2015, pp. 5546–5558.
- P. K. Vijayan, A. K. Nayak, D. Saha, M. R. Gartia, "Effect of loop diameter on the steady state and stability behaviour of single-phase and two-phase natural circulation loops", *Sci. Technol. Nucl. Install.* 2008:672704, 2008, doi:10.1155/2008/672704.
- M. Ishii, W. S. Yang, S. Shi et al., *Investigation of Natural Circulation Instability and Transients in Passively Safe Small Modular Reactors*, final report, NEUP project 12-3496, Purdue University, PU/NE-16-24, 2016.
