# Parameter ledger

The state-space environment deliberately keeps functional parameters separate from transient state, policy and environment. This list tracks the original research scope; "implemented" means present in the synthetic model, **not empirically known** for a professional athlete.

| Family | Parameter | Current status |
|---|---|---|
| Morphology | Height, mass, wingspan, shoulder width, dominant/nondominant arm length, effective racket reach, shoulder/crouch height, jump, narrow front FH/BH strike shells | Active |
| Morphology | Anatomical segment lengths, individual joint limits, center of mass, posture, racket grip, detailed one- vs two-handed backhand body mechanics | Future detailed calibration; backhand reach and hands are configurable |
| Locomotion | Max longitudinal/lateral speed, acceleration, braking, reaction-delay momentum, turning, boundary/runoff, recovery target | Active |
| Locomotion | Direction-dependent acceleration and balance, sprint energy, standing and stretched reach | Functional approximation; mass/effort and balance affect movement/precision |
| Locomotion | Limb-level steps, detailed torso orientation and footwork, lateral lunges, force-velocity dynamics | Future humanoid biomechanics |
| Stroke | Forehand, backhand, slice, drop, lob, volley, half-volley, overhead, flick, runaround | Active conditional synthetic tables; no serving model by design |
| Stroke | Speed ceiling, ordinary topspin RPM anchors, spin component limits, preferred height, correlated direction/depth error, pace/spin error, recovery/prep time, miss probability, effort | Active |
| Stroke | Racket angle, strings, impact location, ball-string friction, muscular force and style-specific biomechanics | Future calibration and detailed contact solver |
| Ball | Position, velocity, full angular velocity, mass, radius, moment of inertia, drag, wind-relative lift, spin decay, gravity | Active |
| Ball/surface | Restitution, slip friction, tangential retention, net/court geometry, contact patch, surface variation | Active; simplified impacts, no deformable-ball solver or detailed tape/post rules |
| Air | Wind vector, air density, temperature/altitude conversion | Active; randomized priors, no turbulent wind dynamics |
| Ball wear | Parameter variation in drag/lift/spin decay | Active as fixed or randomized priors; dynamic wear not yet active |
| Fatigue | Legs, upper body, coordination, endurance as independent state variables; accumulation/recovery, stroke impulse, individual functional thresholds/sensitivity | Active and can initialize at any state without prior match |
| Fatigue | Effect on locomotion, jump, reaction, preparation, recovery, spin, shot pace and execution variance | Active functional approximation |
| Perception | Reaction, anticipation, estimated intercept uncertainty, attacker deception proxy, pressure-linked error, timing precision | Active synthetic parameters |
| Decision psychology | Risk tolerance policy prior | Recorded, not a physical constraint; actual choice learned through reward |
| Decision psychology | Composure after errors, concentration, adaptation, mental fatigue, tactical discipline and persistence | Future latent state/policy inference; not inferred from match outcomes as diagnoses |
| Match context | Pressure/score proxy, fatigue/readiness, elapsed point time, current hitter and bounces | Active; no serving, set or game scoring dependency |
| State-space entry | Arbitrary feasible contact state or arbitrary still-live airborne state with reaction/preparation/recovery context | Active |
| Policy | Recovery target, stochastic outcome, robust population opponent schedule, fixed-opponent response and counterfactual evaluation | Active; restricted game-theoretic meta-solver |
| Uncertainty | Heterogeneous synthetic population, stochastic execution, perception noise, domain randomization, paired intervals | Active |
| Uncertainty | Real-player posterior over capabilities, joint latent state and measurement errors | Planned; sparse physical inference and calibration tools in place |

The next scientific work is **not** merely adding parameters. Gather evidence to distinguish which of these quantities are observable, identifiable under experimental control, and appropriately represented as uncertain latent variables. Unobservable traits should remain uncertain, and simulated predictions require physical, predictive and prospective prescriptive validation.
