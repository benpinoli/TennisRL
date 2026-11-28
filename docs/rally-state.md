# State-space tennis (no serving dependency)

The research unit is now a **rally initialized directly at a feasible racket-contact state or still-live airborne state**. Starting a point does not require the preceding shot history, set score, or serving policy. The initial distribution is synthetic and deliberately diverse; it is not intended to replicate the distribution of observed professional rallies. Eventually fit it to authorized tracking data or use a specific tracked snapshot for paired counterfactuals.

## World and Markov state

- Immutable world parameters: ball mass/radius/aerodynamics, spin decay, surface restitution/friction/deformation loss, air density, wind, court geometry and integration settings.
- Immutable player capabilities: morphology, acceleration, braking, turning, reach, maximum speed, handedness, anticipation, trajectory uncertainty, strength, timing precision, balance and separate stroke-specific distributions.
- Dynamic state at the decision boundary: 9-dimensional incoming ball state (position, translational velocity, angular velocity), both players' court positions and velocities, four fatigue dimensions per player, recovery readiness, available preparation window, pressure context, current hitter, incoming bounce count, elapsed point time and terminal/truncation fields.

The simulator advances only from this state plus the current intended shot, explicit random key, profiles and world. No hidden previous point history enters the transition. Fatigue and leverage are independently initializable from any physically valid snapshot; elapsed time and shot count track the current simulation episode only. For example a counterfactual on a player after two hours can directly set fatigue without simulating earlier points. If a later model needs unobserved effects of history, expose them as latent state variables and estimate their posterior rather than implicitly depending on episode history.

### Entry between contacts

`FlightSnapshot` represents the ball while airborne, including after one legal bounce. It contains both players' position, velocity, fatigue and readiness, the last hitter, bounce count, remaining reaction delay, accumulated preparation and scheduled recovery target. `advance_from_flight` advances that state to the next contact or terminal outcome without reapplying the previous stroke workload or fabricating past shots. See `examples/inflight_snapshot.json` and run `python -m tools.counterfactual --inflight examples/inflight_snapshot.json`. The acquisition pipeline should estimate these contextual variables if they are not observed.

## Fatigue

Four normalized latent workload states: legs, upper body, coordination, endurance. These are not medical ratings or inferred athlete diagnoses. Each has independent accumulation, recovery, stroke-load, functional impairment sensitivity and onset-threshold parameters. With work fraction e, the continuous model is

    df/dt = a * e * (1-f) - b * (1-e) * f

The implementation uses the constant-workload exact update, plus a saturating stroke impulse. Movement effort depends on actual speed, acceleration and mass; rest can permit recovery even within a point. Fatigue reduces movement speed, acceleration, deceleration, turning, jump and shot speed/spin ceilings; increases reaction, preparation and recovery delays, and increases execution variance and miss probability. Rates and effect coefficients are illustrative bounded priors, to be estimated empirically.

## Action and execution

Each action specifies an intended landing target, normalized pace effort, three spin components (axial, topspin/backspin, sidespin relative to shot heading), stroke type and recovery target. Player-centric axes rotate 180 degrees across court sides. The stroke table has separate conditional envelopes for forehand, backhand, slice, drop shot, lob, volley, half volley, overhead, defensive flick and runaround forehand. No serve action exists.

Execution is stochastic. Correlated lateral/depth errors, pace and spin variation, and missed-contact probability depend on stroke skill, fatigue, pressure proxy, contact height, incoming trajectory, spin, velocity, body movement, reach, handedness and available preparation. Physical capability limits bound output speed and spin. The inverse aim solver estimates a desired launch velocity using a drag-informed time-of-flight guess and numerical corrections. Actual flight uses the physical integrator; net, speed-limited or out-of-bounds shots are genuine consequences, not corrected to land in. Sampled intended target and actual first landing are retained for calibration.

## Transition

1. Current hitter attempts an action; load/recovery change.
2. Forecast receiver intercept windows along the outgoing spin-aware flight, including a legal first bounce. The default margin controller considers the whole flight and selects a comfortable reachable target, rather than the legacy earliest feasible intercept. Forecasting uses observable launch physics; a profile-specific perception error and attacker deception proxy perturb the target.
3. Simulate both players' constrained movement during flight. The receiver coasts on existing momentum until reaction and brakes when recovering, then pursues the estimated intercept; the hitter moves toward their chosen recovery position after stroke recovery. Both update fatigue continuously. Enforce actual racket reach at the current height and current fatigue, and readiness/preparation.
4. Stop at receiver contact, net, first bounce out, second bounce, or explicit numerical timeout. Receiver can volley before a bounce. If contact succeeds the next hitter takes an action; otherwise a legitimate terminal event determines the point winner. Invalid snapshots and numerical/episode limits are unresolved, not fabricated wins.

This is a high-level contact-event environment, not low-level humanoid control. The receiver's within-flight movement policy is currently a scripted predictive controller; optimizing anticipation and footwork decisions is later work. No detailed racket impact mechanics, net tape behavior, full spin-back rules, body yaw or limb-level animation yet.

## Player population and baseline evaluation

Eleven synthetic overlapping capability centers (power, defense, topspin, volley, all-court, pace variation, endurance, anticipation, etc.) generate continuously perturbed profiles; heights and wingspans are correlated but not identical. These are not calibrated pros. Policies receive canonical observations; true opponent fatigue is hidden by default, with an explicit oracle option for ablations. Perfect visible ball/position observation is an initial idealization.

A standard contact prior and a broader coverage prior (including low/high contacts, deep/wide and faster-moving players) are available. A factorized action grid covers 4 depths, 5 lateral targets, 4 pace levels, 6 spin modes, 5 stroke families, 4 recovery depths, 3 recovery laterals. Continuous actions are still available to planners. Scripted safe, deep, angle, adaptive, and random policies are comparisons only. They do not enter reward. Training reward is point win/loss, with limits unresolved. No tactical shaping.

## Commands

```sh
python -m pip install -e '.[jax]'
python -m unittest discover -s tests -v
python -m tools.benchmark_rally --batch 128 --policy-a safe --policy-b adaptive
```

Legacy earliest-controller smoke (JAX CPU, 32 fresh independent point snapshots, 120 Hz, safe vs safe, synthetic heterogeneous players): 97 attempts, 90 launches, 65 returns, 32 decided points, mean 3.03 attempts per point. About 1,117 attempts/s excluding compilation. This tiny benchmark is not statistical validation or full training throughput.

## Validation priorities

- Validate ball and bounce against measured trajectory and spin data; calibrate player movement and conditional stroke error separately.
- Verify reward antisymmetry, legal termination, seeded replay, uniform mirrored cases, timestep stability, and independent fatigue controls.
- Compare learned policies on held-out states/profiles/seeds, compare against multiple scripted and historical policies, and report unresolved rates.
- Check shot distributions, rally lengths, locomotion and contact heights against plausible empirical distributions; do not claim strategies discovered here transfer to real competitors without prescriptive validation.

## Revised contact geometry and fatigue

By default the contact test is a pair of narrow, forward-facing 3D shells, not the historical circular envelope. The strike-zone centers are derived independently from shoulder width, wingspan, arm asymmetry, racket reach, backhand hand count, height, crouch and jump. Both shells share a forward offset (0.55 m for 1.83 m height), curve laterally as contact height changes, and exclude central and rear contacts. Forehand width defaults to 0.24 m (9.4 in); backhand width defaults to 0.15 m (5.9 in). The shell extends from near the floor to at most 0.61 m above head, subject to actual reach. Player yaw remains net-facing. The receiver plans feasible body positions for both hands; a configurable forehand preference biases a feasible runaround. The resulting movement and ball must actually intersect a legal shell. The integrator uses at most 1/360 s substeps for contact checks. This is a functional shape approximation, not measured racket kinematics.

Fresh default maximum speed is 7.6 m/s (17.0 mph); with all fatigue dimensions saturated it is 5.928 m/s (13.3 mph) in the longitudinal direction, and lateral speed is separately limited. Sprint expenditure scales approximately with speed cubed and acceleration squared. `next_point` carries all four fatigue dimensions through a configurable rest interval into an independently initialized contact. Point-only training still rewards point victory, not future match wins, so it does not yet optimize across-point energy conservation. The player can observe the opponent's position and velocity, but not true opponent fatigue by default.
