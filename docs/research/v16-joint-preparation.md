# V16 — preparation from joint trajectories, not stroke clocks

## E28: isolate time from geometry and impact

The previous V15 witness library required .44 s transfer plus .14 s swing
from a compatible eye-level racket pose. Neither constant represents an
empirically measured athlete's minimum time.

For every previously accepted contact configuration \(q_c,\dot q_c\),
keep its coordinate, face, generalized velocity, body, ready configuration,
and nominal follow-through fixed; search time and path family only. One path
is quintic Hermite:

```
u = t/T
q(t) = q_ready + (10u^3-15u^4+6u^5)(q_contact-q_ready)
                 + T(-4u^3+7u^4-3u^5) qdot_contact
```

Start at rest, end at the required velocity with zero endpoint
acceleration. A second candidate shortens the V15 takeback while keeping
its .14 s accelerating swing. Search from .12 to .56 s in .02 s increments
(no assumption of monotonic feasibility). Certify sampled joint range,
rate, acceleration, trunk and segment speed, head speed/height, clearance,
and inverse-dynamics proxy loads. Recheck at 241/41, then 481/81 samples per
phase; reject violating paths. An upper-bound witness is not a proof of
global minimum time and a failed search is not a physiological impossibility.

For fatigue capacity c, slowing a trajectory by running q(c*t) scales
joint velocity by c and acceleration by c^2. The surrogate torque is

```
tau(c) = c^2 (tau(1) - g(q)) + g(q)
```

Within its point-mass approximation, the maximum of |tau(c)|/c on a
positive interval is at an endpoint (same-sign convex or opposite-sign
monotonic signed ratio). Verify endpoint loads and independently
recompute the retimed finite-difference inverse dynamics. Keep the V15
original path as a fallback; new paths are eligible only above their
checked capacity floor. This is still a sampled engineering model, not a
human motor-control or muscle fatigue validation.

The timing-only ablation preserves the previous stochastic kernel. A
separate opt-in switch `joint_timing_difficulty` also replaces the old table
time in the execution difficulty and failure calculation by the matched
joint-path requirement. It is enabled in the V16 stored library. The
remaining legacy shell contacts still use their existing heuristics until
they have genuinely verified joint coverage; they are not falsely
presented as joint-simulated contacts. No learned weights, point rewards,
movement limits, preparation of legacy strokes or ball physics changed.

## Results

95 identical V15 endpoints considered, 84 with shorter checked paths (47
direct, 37 staged). Fresh minimum witnessed duration cut .22 s, sweep
.26 s; median over all accepted V15 cut/sweep contacts .47/.48 s rather
than .58 s. Four at or below .30 s. 11 retain original schedule. All 84
passed the 481-sample recheck; no racket head speed or height limit
violation, max sampled head speed 25.09% of individual cap. 81 of the
faster candidates have checked fatigue floor .60, three .63–.65.
These are compact defensive motions, not estimates for full ATP strokes.

Short-window actual impact tests: 252 of the previous 255 legal direct
cases had a faster matching template. At the midpoint between their
fastest matching time and .58 s, old V15 rejected every initial contact;
derived-timing execution accepted and legally launched all 252. All
252 actual post-impact trajectories independently reconstructed and
passed dense post-impact checks. Deliberately enriched exact prepared
states; no estimate of how often such shots occur.

Independent ordinary matched audit, 1,152 points (9 surface/prior strata
×128) using both frozen final V14 policies: 568 wins, 385/873 receiver
contacts, 1,723 total launches in each condition; zero changed paired
winners, zero witness attempts or launches, zero cap violations. The
timing intervention did not change ordinary play.

## E28 causal decomposition: positioning versus planning

On 576 independently seeded initial states the frozen V14 made 518
first launches, 243 receiver contacts, 230 legal first balls unreturned
(after a legal bounce, double bounce or net). Actual recorded
receiver-side live frames: none of the 230 misses came within the
existing central contact patches at any sampled time. Nearest footprint
gap minimum .642 m, median 2.908 m; 11 within 1 m, none within .5 m.
Four legal misses intersected an original shell geometrically. This
diagnoses realized movement, not the reachability of counterfactual
stances.

Instrument the actual intercept planner without changing decisions.
Out of those same 518 launches, a mapped stance was movement/height
feasible in the planner for 156; original V15 finite ready/load
requirement on 128 and time-feasible on 123. V16 makes these 149 and 147.
Yet neither planner ever selected a feasible mapped stance (two
infeasible fallbacks in each). Ordinary feasible forecast count 277 in
all. Thus it is false to infer from non-activation that there were no
forecast opportunities. The existing ranking and subsequent movement
must be tested separately from the timing gate.

## E29: canonical ready-state and ordinary lateral contact pilot

The V15/V16 neutral head coordinate is compatible with multiple joint
poses, different across witnesses. A future controller cannot know
which shot to play in advance and choose its initial joint configuration
accordingly. For an exploratory separate study, select one collision-checked
eye-level joint configuration per exact profile (from existing ready
poses) and require every path on that profile to start there. No
stroke-table or old compact-time gate; solve a direct joint path.
Reference-height grid centerline and two dominant-side offsets (0, -.70,
-1.00 m), ball heights .65, 1.00, 1.35 m; body-scaled. Test low-speed
block 1.5 m/s forward and -.5 m/s vertical, sweep 7 and 4 m/s, and fast
sweep 15 and 6 m/s. Time grid .18–.84 by .06 s. Single-arm only. Candidate
generation remains conservative (terminal solver's short swing
endpoint prefilter); all paths checked independently at 481/81.

136 candidates, 80 verified (one rejected by third recheck).
Blocks 55/72, median .54 s (range .18–.78); sweeps 22/48, median .63 s
(.36–.84); fast sweeps 3/16, .48–.54 s. These values depend on exact
contact height, pose, velocity and body. Median block times for
low/mid/high heights .66/.54/.48 s, respectively; small selected sample,
not player-specific empirical norms. Higher speed does not guarantee
longer time across different, selected endpoint geometries.

1,215 stationary exact-center passive-impact tests (6/12/20 m/s incoming
ball, 2.5/8/10.5 m depth), 705 launches, 144 legal landings with dense
post-impact follow-through, energy and torque-proxy checks. 108/405
legal at 2.5 m, 23/405 at 8 m, 13/405 at 10.5 m.
56 legal cases overlapped legacy shell union. No fast-sweep template
produced a legal return. Maximum legal speed 30.98 mph; block maximum
11.39 mph. The common starting pose is an important improvement in
interpretability but the library cannot yet replace the ordinary
groundstroke kernel. Keep E29 offline; no RL training.

## Explicit test that old preparation times are irrelevant for joint contacts

Eight representative short-window contacts, one per exact body, with
normal execution noise and fixed random keys. Change *all* entries in
the old stroke preparation table from .01 s to 1.50 s. With derived
timing difficulty enabled, launch, actual preparation, difficulty,
failure probability, miss flag, workload and recovery delay were
unchanged to 1e-6 in all eight. With the previous table penalty enabled,
failure probabilities changed substantially (e.g. .01119→.02023).
The new joint branch is therefore independent of that obsolete clock
in both feasibility and stochastic execution. Legacy shell branches
remain unchanged. Checks do not establish that the old noise kernel is
a calibrated model of actual execution error.

## E30 — force a feasible mapped stance as a causal diagnostic

Independent 576 first states, frozen V14, 525 actual first launches.
For the treatment only, prefer a feasible mapped forecast target over
an ordinary feasible target; never relax a physical gate or alter
reward, and never enable this diagnostic by default. Use identical
incoming launch, receiver intent, movement/random keys and tactical
reply sampling. Compare legal reply flight, not point win.

| Metric | Normal ranking | Diagnostic priority |
|---|---:|---:|
| Forecast mapped time-feasible | 121 | 121 |
| Mapped stance chosen | 0 | 121 |
| All contacts | 230 | 201 |
| Mapped-only contacts | 1 | 82 |
| All actual reply launches | 193 | 153 |
| Mapped-only reply launches | 1 | 54 |
| All legal reply landings | 155 | 81 |
| Mapped-only legal landings | 0 | 2 |
| Racket-cap violations | 0 | 0 |

Paired gains/losses: contacts 3/32, legal replies 4/78. This rejects
forced priority as a useful policy: many predicted central
opportunities are real contacts but almost none turn into legal replies.
Normal ranking is not demonstrably the major tactical bottleneck. A
map of reachable poses is insufficient for a player to know how to
hit away from an opponent or even get the ball over the net.

## E31 — distinguish tactical mismatch from physical library capacity

Re-run E30 exactly with capture enabled; every aggregate matched. At
all 82 realized mapped-only contacts, save incoming ball velocity/spin,
position, player body speed, fatigue, ready origin, handedness/body
identity, bounces and actual preparation. Enumerate *every* matching
ready witness and eligible family. Compute passive friction/restitution
impulse with actual body motion and fatigue-retimed joint velocity,
dense post-impact geometry/rate/acceleration/load checks and legal
first landing. Ignore stochastic miss and tactical preference; this
estimates a finite-library optimistic opportunity count, not a human
physical upper bound.

59/82 states had at least one physical reply, only 2/82 had any legal
landing; actual policy also produced 2. Accordingly frozen action
selection is not the primary cause of these errors in this pilot.
The discrete outgoing-velocity/face templates are inadequate for the
actual incoming balls and court geometry. They were constructed using
a handful of generic cut/sweep velocities, rather than solving for
a useful post-impact trajectory conditional on the incoming ball.

## Decision / next falsifiable hypothesis (E32)

Do not train V16 or enable forced priority. Next, generate conditional
impact witnesses *from incoming ball and desired legal outgoing
trajectory*, solving coupled joint pose, qdot, face, preparation
and actual impulse instead of enumerating a few arbitrary head
velocities. Sample development states independently of held-out E31.
A useful objective is feasible landing and net clearance subject to
all constraints, not a shaped point reward or an arbitrary pace cap.
Test on a fresh frozen-state sample; report fraction with at least one
legal option, launch speed/spin distributions, actual policy choice,
and missed-reception causes separately. Only if useful coverage
increases should a new JAX map/continuous bounded search enter the
ordinary environment. Need two-hand geometry, lower limbs, other arm,
and measured biomechanical limits before claiming professional
full-stroke physics. Preserve V14/V15; V16 entirely research audit.

Tests: 22 unit/regression tests passed (joint timing, contact physics,
spin/shell, joint policy and rally). Source weights SHA-256 unchanged.
