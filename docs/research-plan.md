# Research plan

## 1. Scientific framing

The project integrates three separable problems: modeling physically feasible outcomes, estimating personalized uncertainties and tendencies, and finding decision policies under competition. Related work establishes feasibility of individual components, not novelty of the full integrated system or improvements in actual professional play.

We model a two-player, partially observable, zero-sum stochastic game. The latent state consists of ball position, velocity and spin; player position, velocity, orientation and functional biomechanical state; dynamic readiness and fatigue; scoring; and environmental context. Stable player parameters are drawn from a capability distribution. Policies condition on their own noisy observation histories, not hidden opponent state.

An intended shot consists of target landing coordinates, speed, continuous angular velocity, stroke type and recovery target. Movement and anticipation occur between contacts. A conditional execution distribution maps intention and current state to realized ball speed, direction and spin. Its covariance changes with movement, contact height, pressure proxies and fatigue. Enforce feasible envelopes rather than merely penalizing implausible shots.

Point-only training uses terminal rewards +1/-1, with direct initial states in contact space rather than simulating serves. Dynamic fatigue and context can be initialized from any plausible state, then evolved within the point. Match-value extensions may later aggregate point outcomes without requiring a serving model. Tactical patterns are evaluated but not explicitly rewarded.

## 2. Simulation fidelity

Use SI units, with a fixed court coordinate convention and explicit frame transformations between competitors. Integrate gravity, quadratic drag relative to wind and spin-dependent Magnus acceleration; calibrate drag/lift coefficients and spin decay against experimental trajectories. Detect net clearance, first and second bounce, bounce-in/out, and racket-contact events. Surface-specific restitution and tangential friction update both velocity and spin. Test convergence against a high-accuracy numerical solver, especially near court lines and net events.

Locomotion begins with a 2D acceleration, braking, turn-rate and maximum-speed model. Reachability depends on reaction delay, movement direction, time budget, racket reach, stroke preparation time, contact-height envelope and recovery. Both players move during ball flight. No teleportation or instantaneous changes in velocity. Later expand toward learned motor control and validated full-body simulation rather than representing every muscle up front.

## 3. Player model

| Parameter family | Examples |
|---|---|
| Anthropometry | Height, mass, limb lengths, wingspan, center of mass |
| Locomotion and reach | Speed, acceleration, deceleration, turning, lateral movement, jumping, lunging, contact height |
| Strength and endurance | Force-velocity envelope, explosive power, workload tolerance, recovery and repeated sprint capability |
| Perception and coordination | Reaction time, anticipation, trajectory uncertainty, timing precision, balance |
| Stroke-specific execution | Speed/spin envelope, directional/depth accuracy, net clearance, preparation, recovery, error covariance under pressure and motion |
| Dynamic state | Leg/upper-body fatigue, coordination, endurance, readiness |
| Policy tendencies | Risk tolerance, adaptation, rhythm, recovery choices, stroke selection |
| Context | Court surface, ball wear, temperature, altitude, wind, score |

Model forehands, one- and two-handed backhands, slice,  drop shots, lobs, volleys, half volleys, swinging volleys, overheads, passing shots, defensive blocks and run-around forehands incrementally.

Synthetic population: aggressive baseliner, defensive counterpuncher, heavy-topspin player, serve-and-volley player, big server, all-court player, flat hitter, tactical disruptor, endurance specialist, explosive shotmaker and anticipation specialist. These are overlapping regions of continuous parameter space, with bounded distributions and explicit uncertainty, not rigid classes or rankings of real athletes.

## 4. Learning and adaptation

1. Scripted policies provide reproducible baselines.
2. Train PPO or SAC against fixed opponents, compare to simple optimization and analytic heuristics.
3. Add historical checkpoint opponents and role-balanced league play.
4. Train recurrent, player-conditioned policies against diverse capability distributions and held-out opponents.
5. Explore policy-space response oracles (PSRO) and approximate best responses using cross-play payoff matrices.
6. Estimate opponent policy posteriors from evidence; optimize a robust best response with uncertainty and opponent adaptation.
7. Add online state estimation and hierarchical biomechanical control only after physical/predictive validation.

Evaluate both minimax performance across a population and expected best-response performance under an estimated opponent distribution. Monitor strategic cycling, overfitting, simulator exploitation, and uncertainty sensitivity. Use independent seeds and held-out parameter distributions; do not claim exact Nash equilibrium from a finite league.

## 5. Calibration and data

Infer a joint posterior over player parameters, trajectories and latent states given authorized match observations. Begin with synthetic recovery tests, then estimate camera homography; court and player tracks; ball location and bounces; stroke type; and physics-constrained 3D trajectories. Use hierarchical Bayesian models, latent state-space models, imitation learning and simulation-based inference as appropriate. Preserve observation noise, missingness and posterior uncertainty.

High recoverability: visible court position, movement, shot placement, recovery and observed stroke distribution. Moderate: speed, reaction delay and movement anticipation with good footage. Lower: spin, joint angles, intended landing target, fatigue and readiness. Individual muscle forces are generally not recoverable from ordinary footage. Intention-versus-execution is not identifiable from outcomes alone; practice data and controlled interventions improve identification.

Mental-state labels must remain uncertain, descriptive latent variables linked to observations (such as execution variance on high-leverage points), not diagnoses or claims about personality. Fatigue, tactics, injury and random variation may be confounded.

Sources of interest: Match Charting Project, CourtVision/Hawk-Eye tracking research, TrackNet, Vid2Player3D, and SportsNGEN. Verify actual availability, consent, redistribution and licensing separately; do not assume proprietary professional tracking is available. Use licensed or consented footage only.

## 6. Dynamic fatigue and form

Model separate bounded stochastic fatigue states for legs, upper body, coordination and endurance. Workload drives accumulation; recovery between efforts competes with accumulation. Parameters must be calibrated rather than chosen to reproduce an anecdotal player decline. Fatigue influences speed, acceleration, feasible strike envelope, attainable pace, reaction time and execution covariance. Use uncertainty-aware online estimation and later model predictive control.

## 7. Validation

| Level | Scientific test |
|---|---|
| Physical | Measured trajectory and bounce error, timestep convergence, movement envelope, scoring and event correctness |
| Predictive | Held-out point-win Brier score/log loss, calibration curves, rally length, player/ball position, shot pace/spin/placement distributions |
| Prescriptive | Prospective randomized practice interventions comparing model tactics with conventional coaching |

Compare with Elo, Markov models, coaching heuristics, behavior cloning and nonpersonalized self-play. Test unseen players, opponents, dates and surfaces. Quantify uncertainty over seeds and matches with matched evaluation conditions and paired confidence intervals. Run sensitivity analysis and ablations for physics, fatigue, stochastic execution, personalization and league diversity.

A simulated win-rate increase is a hypothesis about real tennis, not proof. Ultimately partner with willing BYU tennis athletes and qualified coaches, use an appropriate consent and research-review process, and preregister randomized crossover experiments. Do not issue biomechanical recommendations before independent validation.

## 8. Long-term milestones

- Weeks 1–4: reference physics/rules, acceleration-constrained movement, execution kernels, scripted point games, GPU benchmarks.
- Weeks 5–8: richer player distributions, scoring, fatigue and baseline RL.
- Months 3–4: population self-play, cross-play, throughput tuning and ablation study.
- Months 5–8: tracking and trajectory calibration, small consented datasets and posterior inference.
- Months 9–12+: personalized tactical counterfactuals with uncertainty; prospective test planning.
- Year 2+: full-body control, motion experiments, external validation and coaching prototype.

Suggested stack: Python/NumPy/SciPy reference; JAX/XLA, vmap, jit and scan for batched simulation; JAX/Flax or PyTorch RL; NumPyro for inference; Parquet/Polars for trajectories; TrackNet/pose models for tracking; MuJoCo/MJX or Isaac Lab for later full-body work; Slurm for BYU scheduling. Record commits, configuration, seeds, hardware, checkpoints and metrics for each experiment.

Suggested team: RL/scientific computing lead, scalable multi-agent RL researcher, tracking/inverse-modeling engineer, and tennis biomechanics/coaching specialist. The early synthetic work can begin with one or two developers; calibration and validation need domain collaboration.
