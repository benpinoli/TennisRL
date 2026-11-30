# V15 — conservative articulated central-contact pilot

## Hypothesis and intervention

E26/E27 distinguish **touching the ball** from **producing a useful shot**.
The legacy contact shells remain unchanged. Add only a finite union of
small oriented stringbed patches supported by an actual trajectory in the
provisional 12-DOF dominant-arm model. A patch is *not* a full reachability
envelope. An unsuccessful optimizer is *unresolved*, not a proof of impossibility.

The pilot uses eight exact synthetic bodies sampled from the 44-profile
population (height quantiles, seed 1051). There is no interpolation across
unmapped bodies or empty cells, and no expansion of the two-handed backhand.
Handedness mirrors polar vectors and transforms angular velocity as an axial
vector. The intended racket face, head velocity, ball center, and actual outgoing
ball are separate quantities.

### Kinematic and kinetic proxy

The starting racket head must be compatible with the eye-level neutral ready
pose. A quintic .44 s transfer to the swing start, .14 s accelerating swing and
.18 s nominal braking follow-through form a continuous position and velocity
trajectory. The solver enforces joint limits, joint speed and acceleration,
and sampled clearance from a simplified torso, head, own arm, racket and ground.
A point-mass inverse-dynamics proxy uses
`tau = sum J_i^T m_i (J_i qdd + Jdot_i qd + g) + I_diag qdd`.
The limits are engineering priors, not measurements of individual athletes.
Fatigue slows the nominal path and lowers the allowed generalized load.
An actual full neutral joint configuration is not present in the rally state;
the racket-head condition alone cannot establish that the player is in that pose.
Root motion and lower limbs are not jointly solved, and the opposite arm is
not represented. No recommendation to real players is validated by this pilot.

At contact, a small stringbed patch uses its point Jacobian
`J_c = J_head + omega_j cross tangent_offset`. The effective inverse mass is
`W = J_c M^-1 J_c^T + I_3 / m + (r^2/I_ball)(I_3 - nn^T)`.
For relative closing velocity u, choose an impulse j with positive normal
component, Coulomb cone, restitution `n^T W j = (1+e)n^T u`, and
`delta E = .5 j^T W j - j^T u <= 0`. Finite candidate search approximates
the energy-minimizing friction impulse; this is not an exact continuous
contact/friction solver. Generalized racket velocity changes by
`-M^-1 J_c^T j`; the ball receives the opposite impulse and associated spin
change. Check post-impact joint range, rates, acceleration, contact-local load,
sampled collision and energy. The outgoing trajectory is a physical result,
not the requested landing target. Follow-through is independently rechecked
for useful direct returns with denser samples and changing inverse dynamics.

## Experiment design and checks

1. 288 original requested position/velocity/face combinations, multiple solver
   starts and 121 samples per phase with 21 load checks; additional 138 higher
   speed/loft candidates at already supported cells after the initial targeted
   audit showed no baseline-depth legal returns. This is a development-stage
   refinement, not a prespecified independent trial.
2. Recheck every accepted candidate at 241 samples per phase and 41 load
   samples per phase. Keep the geometric tolerance, priors and limits fixed.
3. Direct noiseless stationary contact test at 2.5, 5 and 8 m from the net;
   incoming speeds 6, 12 and 20 m/s; fixed incoming spin. Verify old shell
   rejection, actual impulse, cap and legal first landing. This test is
   specifically enriched for exact witness centers; it is not a population
   return-rate estimate. Reproduce legal launches and recheck postimpact paths
   with NumPy inverse dynamics.
4. Independent matched frozen V14 audit on ordinary starting-state priors with
   only the focal player's map enabled; same policies, same draws, same point
   reward. No learning. Interpret rare activation as low coverage, not efficacy.
   Preserve both final V14 checkpoints; SHA-256 verified before experiment.

No model promotion unless there is material useful coverage, no physics failures,
and a controlled audit supports further testing. Small sample and fixed-policy
limitations prohibit a claim of real-world causality. A future model needs
closed-chain two-hand mechanics, lower body and opposite-arm geometry,
measured contact/prep/speed envelopes, continuous coverage with held-out
validation, and calibrated perturbations of execution.

## Completed pilot results

- 426 optimization candidates: 96 passed the first checks, 95 the denser
  recheck (40 cut, 55 sweep, 19 centered). All 8 profiles had at least one
  witness. Mirror, wrong-body and neutral-ready guards checked on all 8.
- 1,215 exact-center direct scenarios, none accepted by the legacy shells.
  All were geometrically admitted by the extension; 558 actual launches;
  255 landed legally (35 within 2.5 cm of the centerline). The 405 scenarios
  at each depth produced respectively 91, 83 and 81 legal landings at
  2.5, 5 and 8 m. The deepest successful trajectories were 21.56–31.46 mph,
  not professional attacking groundstrokes. All 255 legal launches were
  independently reconstructed in NumPy and passed dense post-impact
  collision, range, rate, acceleration and inverse-dynamics proxy checks.
  Minimum sampled post-impact clearance 9.92 mm, maximum load ratio .934.
- Ordinary frozen V14 matched audit (576 identical initial states across
  3 surfaces × 3 priors): 287/576 wins in both conditions, no paired winner
  changes, 214/438 contacts, 871 launches total, 10 five-plus-launch points,
  zero racket cap violations. **Zero new witness attempts or launches**.
  This is evidence of inadequate operational coverage, not evidence that
  permitting a central contact improves or worsens general point outcomes.
- Enriched integration check: select 64 exact prepared central states from
  the direct legal-landing set, fixed seed 97520, then use stochastic
  frozen V14 action selection and normal execution noise (seed 97531).
  Legacy engine rejects all 64 initial contacts and returns invalid initial
  states (not point losses). With the extension, all 64 attempts activate
  the new witnesses, 61 launch the initial shot, 60 of those are met by
  the receiver, all 64 points resolve, 25 focal-player wins, 148 total
  launches, 2 five-plus-launch points, no racket cap violations. These
  cases were deliberately selected for feasibility; they demonstrate
  integration and some playable trajectories, **not a paired win-rate gain**.

**Decision:** do not promote or retrain on V15. The initial hypothesis that
simple shell expansion materially rescues ordinary misses was not supported
by this sparse conservative map. The next falsifiable experiment is an
offline missed-flight decomposition: (1) trajectory passes near a
kinematic patch anywhere, (2) compatible ready pose/preparation available,
(3) actual reachable stance, (4) legal impulse/follow-through available.
Then add compact, shorter-preparation trajectory families only where the
diagnostics and measured movement support them. Require nonzero activation
in a new ordinary held-out point sample and rerun the physics checks.
