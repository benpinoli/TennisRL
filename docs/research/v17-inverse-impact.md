# V17 — incoming-conditioned inverse joint impact (E32)

## Preregistered gate and scope

V16 E31 showed that only 2/82 mapped contacts had any legal reply in the
finite joint-motion library. The proposed V17 qualification was at least
50% legal opportunity coverage, zero certification violations, and improved
ordinary defense before a fixed 200,000-point training pilot.

Use the existing single-arm 12-DOF body, exact eight mapped synthetic
profiles, original patch geometry, fatigue capacity, all joint/racket
limits, point-mass load proxy, ball parameters and passive impact law.
Frozen V14 tactical/controller weights. No change to reward. Captured
contacts come from an explicitly diagnostic priority intervention (not a
population return-rate estimate); the receiver was actually moving under
V16 and each state records ball velocity/spin, player root velocity, body
identity, fatigue, contact location, bounce count and available preparation.
The model is still conditional on a compatible neutral *head* position and
the particular ready joint pose of a matched witness, and does not solve
lower body movement or both arms.

## Conditional inverse

For a prescribed outgoing velocity v*, set j*=m(v*-v_in) in the
body-relative right-arm frame. For the existing pose q and unit normal n,
the material contact Jacobian J_c includes the stringbed offset and the
inverse mobility is

```
W = J_c M^-1 J_c^T + I_3/m + r^2/I_ball (I_3 - n n^T)
```

Require positive normal component and Coulomb cone:
`j_n>0, ||j_t||<=mu*j_n`. For an inverse sticking candidate, restitution
gives

```
u = W j* - e/(1+e) (n^T W j*) n
v_racket = v_in + omega_in cross (-r n) + u
J_c qdot = v_racket
```

Spin is not independently prescribed: `omega_out=omega_in+(-rn) cross j/I`.
Generate candidate legal outgoing velocities from actual contact geometry,
a ballistic target grid, and vectorized RK4 with drag/Magnus/spin decay.
This prefilter is conservative and not the acceptance test. Solve
box-bounded regularized least squares for qdot, deriving bounds from the
sampled whole prepath, actual postimpact recoil, ranges, velocity,
acceleration and trunk speed. If necessary, solve a bounded IK variation
of face loft/yaw at the same ball center. Search direct, staged and
fixed-takeback-waypoint preparation curves. The waypoint is inherited
from the original matched motion, not a separate assumed stroke clock.
Time candidates do not exceed the captured window (except the diagnosed
rounding issue below); no claim of minimum time. The actual forward
Coulomb/restitution solver, recalculated spin, energy loss, contact
cap/height, path, loads, and full reference first-flight landing must
then pass. The inverse target is never used as an injected ball launch.

All motion constraints are applied at actual fatigue capacity: joint
rates, acceleration, horizontal segment speeds, racket head speed,
and torque proxy. The postimpact brake uses the actual recoil, not the
desired terminal velocity. The 41/9 and 241/41 initial sampled checks
are followed by independent 481/81 verification, finite-difference
material-point Jacobian, reproduction of the impulse and the actual
landing at 1/480 s. Like V16, these are engineering surrogates, not
empirically calibrated limits or continuous collision proofs.

## Development and frozen holdout

Random 20-contact subset of the original E31 data only; initial search
6/20, improved per-pose search/bounds 11/20, fixed-waypoint path family
14/20. Freeze algorithm hash and parameters (7 face adjustments,
520 inverse-rate solve attempts, 1 accepted trajectory per state).
Independent seeds 100301-series: 576 initial snapshots, 103 mapped
contacts under diagnostic priority. No policy training or holdout tuning.

| E32 actual captured contacts | Legal reply exists |
|---|---:|
| V16 all matching static templates | 2 / 103 (1.94%) |
| Inverse search initial two checks | 67 / 103 (65.05%) |
| Independent strict third check | 55 / 103 (53.40%) |
| Deterministic microsecond correction + third check | 66 / 103 (64.08%) |

The original third check rejects 11 candidate preparation durations
rounded up by 0.29–4.73 microseconds relative to the actual available
window, and one additional dense load failure. Preserve the strict
55/103 result as the primary frozen result; strictly enforce the
available window rather than waive the tolerance. A separate deterministic
correction clamps only the eleven rounded durations to the recorded
window, with identical q, dq, face, incoming and outgoing ball. Re-run
the full third check; 11 restored, one load failure remains rejected.
The accepted 66 have no observed constraint violations in the tests.
The exact 95% binomial interval is 54.0–73.3% (enriched sample; no
independent empirical human claims); 64 gained and 0 lost vs V16.

Certified shots: 18.95–37.26 mph, median 27.75 mph; spin magnitude
297–3,757 RPM, median 1,390 RPM; 31/66 use adjusted face, 50/66 via
path and 16/66 staged. Witnessed preparation .627–1.707 s, median 1.259
s, not optimized for speed and not a demonstration of fast emergency
blocks or ATP attacking strokes. These particular captured incoming
balls were 9.5–34.1 mph, with receiver body speed up to 6.65 m/s.
Most useful options are defensive redirects/lobs. The 50% conditional
opportunity target is achieved even under the strict original check.
This is a **constructive offline existence result**, not improved
ordinary rallies or a trainable policy.

## Computational result and E33 deployment test

Offline solver time median 4.65 s/state (including IK and search,
shared CPU contention), too slow for point training. Implemented
JAX analytic point-mass inverse dynamics, a bounded projected
accelerated-gradient rate kernel, and compiled dense path verification.
At the 67 proposed held-out paths, JAX agrees with all 67 corrected
NumPy path outcomes (including the dense load rejection). Warm
481/81 path check median 12.54 ms; bounded-rate microbenchmark median
.464 ms, all 67 geometric targets have residual <=.06 m/s. This is
verification/rate-solve throughput at already-known poses, not an
end-to-end online search or integrated training runtime.

E33: test a conservative compression distinct from the E32 state-wise
optimizer. Generate certificates on the full **development** 82-state
E31 set only. Convert each to a reusable nominal joint motion (with
slower alternatives if necessary), check no-ball follow-through,
nominal joint/path constraints at 481/81, and analytic fatigue-load
interval endpoints with explicit finite-difference recomputation.
Keep unchanged V16 library; append only accepted development templates.
At runtime the existing map computes actual passive impact against
incoming ball, not the development outcome. This is a finite library
approximation, not a live inverse search. Independent 101301-series
captured-state enumeration and forced-priority diagnostic; independent
102301-series ordinary matched point audit. No holdout certificates are
used to construct the runtime library.

### E33 results and decision

Full E31 development set 62/82 initially solved; 58/62 converted to
reusable nominal motions after independent nominal and fatigue-load
checks. All eight bodies represented; nominal prep median 1.178 s.
No held-out certificates included. Separate 101301-series 115 mapped
contacts: original finite library 2/115 legal options, augmented
library 17/115 (14.8%), 15 gains/0 losses. Physical-impact opportunity
79→87. This is a real gain but much smaller than the state-conditioned
optimizer, and below the 50% capability gate for a deployable model.

Live diagnostic first-flight audit, same 528 incoming launches/keys:

| Metric | V16 priority | Compressed V17 priority |
|---|---:|---:|
| Mapped stance planned | 157 | 160 |
| All contacts | 231 | 236 |
| Mapped-only contacts | 115 | 124 |
| Mapped reply launches | 74 | 82 |
| Mapped legal replies | 1 | 9 |
| All legal replies | 78 | 83 |
| Racket cap violations | 0 | 0 |

Unmodified normal ranking produced 180 legal replies with either
library; forced priority remains substantially worse, so never enable
it as the default. Ordinary matched 576 points (102301-series, V16 vs
compressed V17, normal ranking, focal-side map) exactly equal: 299 wins,
225/460 contacts, 928 total launches, zero witness attempts/launches,
zero racket-level violations, zero paired winner changes.
No improvement in ordinary defense. **Do not launch the 200,000-point
training pilot.** The state-wise mathematical feasibility gate passes,
but the deployable compression and ordinary gameplay gate do not.
The runtime verifier and rate solver are promising computational
building blocks, not a complete live solver.

Next E34: implement a bounded batched JAX conditional search with
pose/face variants constructed on development geometry only, analytic
rate bounds, vectorized target velocity candidates, actual forward
impulse and path certification. Keep continuous shot capability
conditioned on the incoming ball; use learned movement preference
or a physically evaluated fallback, not blanket map priority.
Measure end-to-end coverage and latency on another untouched capture
set, then legal-reply/point outcomes in ordinary play. No training
until the operational gate passes.

12 relevant unit tests passed: inverse sticking/flight/linear bounds,
existing articulated impact and preparation, analytic autodiff load and
bounded rate solver. Both original final V14 checkpoint SHA-256 values
unchanged. Source, frozen protocol, summary and compressed **development**
library committed; raw state/trajectory certificates archived separately.
