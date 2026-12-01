# V18 — functional capabilities instead of articulated neuromuscular trajectories

## Scope and model

Pivot authorized by user after inspecting the extreme wrist motions in
V17. Preserve V17's research, and V14's actual ball, surface,
movement, reaction, split-step, fatigue, scoring and policy checkpoints.
Anatomical inverse solutions are **not** used in V18. The model is
a provisional functional description of what a human can accomplish
from a state, not a human musculoskeletal simulation.

For stroke k, height z, body-relative position c, incoming velocity/spin,
body velocity, fatigue, readiness and profile, define a continuous
contact region and a quality scalar Q(c,k,body) in [.25,1].
The original anthropometric side-specific reach is the anchor. Both
forehand and backhand outer reach remain limited; the innermost drive
requires lateral separation (except nearly centered low sweeps).
Compact slices and volleys are allowed at the centerline, never behind
the body. The two sides have separate lateral limits, and widths do
not represent arbitrary omnidirectional reach. In mode 3+, forward
position is bounded [.24,.92] m scaled by height and exact combined
forward/lateral quantity satisfies the height-dependent outer radius
derived from the original envelope. Two adjacent lateral bands are
planning representatives of the continuous region; contact is checked
against actual position, not a discrete patch or chosen representative.
Stroke-specific bounce and height eligibility remain enforced.

Quality falls smoothly with lateral deviation from a comfortable locus,
forward deviation and height. Mode 4 corrects the overhead optimum
to the area above the shoulder rather than the groundstroke lateral
shell, and accounts for motion-induced loss of stable power (maximum
18% drives, 10% compact; scaled by balance and actual running speed).
Q reduces the player's stroke speed cap and spin ability; fresh
comfortable forehands retain the existing table's player-specific
pace/spin priors. Add an explicit quality-conditioned multiplier to
the existing correlated Gaussian aim/pace/spin errors and execution
failure: sigma*(1+.90*(1-Q)), failure*(1+.80*(1-Q)). No hard-coded
winning objective or preference to hit away from opponent.

Preparation is placement time from the abstract racket origin plus
stroke-specific functional setup, with compact strokes quicker.
A finite extra time margin is needed for full head speed; a contact
at minimum preparation is not automatically a powerful shot.
The recovery origin is abstract contact position; recoil speed bounds
braking time and existing stroke recovery plus fatigue governs subsequent
readiness. No invented arm paths.

The execution kernel retains the policy's original action space and
correlated Gaussian intended target error, stochastic pace/spin, and
independent miss. The noisy intended launch is a proposal, not the
actual ball outcome. Infer desired effective racket impulse, project
spin change into the feasible Coulomb cone, infer a reduced-order
face and velocity, bound head speed by location, profile, fatigue
and preparation. Evaluate eleven head-speed fractions with the
existing passive oblique collision; choose closest to desired
velocity and spin subject to conditional output pace/spin frontier,
positive forward direction, restitution, friction, energy, and head
speed. Actual angular and translational changes share the same
impulse. No post-collision velocity/spin clipping, no legal-landing
oracle, no shaped reward. Net/out/failure remain possible. Full ball
flight, air drag, Magnus, bounce friction/restitution unchanged.

## Controlled progression

- Mode 1: functional timing and impact only, legacy geometry.
- Mode 2: add contiguous inward contact bands and modest forward depth.
- Mode 3: extend forward range to include observed V17 actual contact
  centers and couple forward/lateral reach, so corners of the box
  are not automatically reachable.
- Mode 4: mode3 geometry, refined dynamic balance, overhead comfort,
  and explicit reduced-quality error. Configuration is opt-in.
- Mode 5: same mode4 physics, only a fixed intercept score ablation
  with capped excess slack .60m and 1.0*(functional quality-1);
  test whether old controller prefers central weak shots simply
  because more unused movement margin exists. No policy reward changes.

## E35/E36 initial results (modes 1/2)

Independent 104301-series 576 matched points, all 44 sampled bodies,
same baseline independent initial states and frozen final V14 pair,
only focal side changes. Legacy/mode1/mode2:
wins 293/288/299, contacts 177/179/195, receiver decisions 411/436/435,
total launches 853/892/903, five+ launched points 5/10/12, zero
racket overlimits. Mode2 174 outside-legacy-union attempts, 157 launches.
Warm per 512 points 4.62s legacy, 7.42s expanded on this CPU; no joint
search in runtime. Second 105301-series symmetric both-side experiment
576 matched points: contacts 204→265→282, total launches 910→1035→1075,
five+ points 11→28→34, 251 new contacts/233 launches in mode2, no caps.
These are frozen policies, not newly trained performance.

Fixed intent lattice (729 actions/state), no-noise existence tests on
actual previously captured states from V17 diagnostic movement:
mode2 71/103 with legal reply, 28 no eligible geometry, 28,145
actual launches independently checked for momentum/impulse, Coulomb,
restitution, angular response, head cap and energy without violations.
Separate 115-state capture: 82/115 legal, zero violations. The 28
geometry misses on the first capture were largely .70–.85m ahead
of torso, consistent with the prior V17 witness positions. We
therefore test coupled forward reach (mode3), not arbitrary radius
inflation.

Mode3 independent 106301-series 576 point focal audit: control/narrow/
coupled wins 310/310/289, contacts 206/227/243, receiver decisions
430/457/473, launches 897/951/978, five+ points 11/25/26, new contact
attempts 211 and launches 190; zero cap violations. On 115-state
captured-state replication, mode3 95/115 legal (82.6%), no geometry
exclusions, zero audited physical violations. More contacts but
frozen policy win regression.

## Refined functional shot checks (mode 4)

Fresh default synthetic player, same -18m/s incoming ball and
roughly 1430RPM incoming spin; 256 noisy executions per controlled
case. Representative no-noise outgoing results:

| State | mph | Spin magnitude RPM | Lateral landing SD (m) |
|---|---:|---:|---:|
| Comfortable FH | 78.8 | 2740 | .147 |
| Low FH | 72.2 | 1733 | .181 |
| High FH | 73.0 | 1674 | .170 |
| Jammed FH | 37.2 | 1809 | .241 |
| Moving FH (5.5m/s) | 68.9 | conditional | .199 |
| Fatigued FH | 55.5 | 2008 | .301 |
| Center slice | 33.1 | 2049 | .227 |
| Center volley, .22 s window | 31.8 | 565 | .253 |
| Center overhead | 71.1 | 47 | .240 |
| Comfortable FH, high-spin intent | 71.8 | 3759 | .143 |

Same 256-key noisy sample. Landing SD is for actual ground impacts,
not the requested target or a success guarantee; all net/out cases
retained separately. Noiseless full-power control aims deliberately
at a generous deep central target. The fatigue and dynamic power
changes are provisional priors, not calibrated from real players.

Mode4 93/115 captured states legal, 39,439 actual launches checked
with zero violations, no geometry exclusions. Same independent
106301 matched ordinary points: 269 vs 310 wins, contacts 248/477
vs 206/430 (52.0% vs 47.9%), 976 vs 897 total launches, 21 vs 11
five+, 218 new contact attempts and 190 launches, zero racket
overlimits. Frozen tactical/controller best response under old
physics is not necessarily good under new physics. Still fails
the predeclared -2pp point-win noninferiority gate. No default
promotion or training based only on higher contact count.

## E39 comfort-aware interception ranking

Preregister fixed mode5 ranking before new 109301-series audit:
cap unused slack at .60 m and add 1.0*(Q-1) to score among existing
feasible candidates. Physically prefer comfortable strikes when the
stance can be reached; emergency compact contacts remain available.
No change to contact field, stochastic kernel, collision, scoring,
movement dynamics or RL reward. Compare legacy, mode4, mode5 on
fresh 576 matched points, same gate. Training flag implemented,
not launched prior to qualification.

Fresh 109301-series paired audit (576 states), legacy vs mode4 vs mode5:
wins 291/245/246; contacts 192/225/229, receiver decisions
433/475/487, total launches 872/937/955, five+ points 8/22/22,
new contacts 207/204 with launches 182/181, zero racket-cap violations.
Focal mean launch speed 50.61/42.71/42.60 mph. Mode5 does not recover
the frozen-policy win deficit. Reject that fixed ranking hypothesis.
The physical capability coverage, more returns, and longer exchanges
are promising, but the frozen V14 policies do not transfer without
loss. The predeclared cross-physics win gate is not met, so no
200,064-point production pilot. Keep V18 opt-in, not new default.
An adaptation experiment with both sides under identical V18 physics
and matched frozen-vs-trained evaluation is a distinct next test;
cross-physics frozen win loss alone does not establish unrealistic
mechanics or predict performance after learning. Do not change
the qualification criterion retrospectively.

Curated mode4 replay seeds 108301: screen 192 frozen-policy points,
31 with four+ launched shots, maximum 10. Three recorded cases have
10, 9, and 3 shots; 8, 7, and 2 launches from outside old strike
shells respectively. Screened counts and winners reverified from
actual recorded integration, no racket-cap violations. Viewer uses
actual height-dependent contact cross sections and recorded ball/
player trajectories, not an invented arm animation.

Thirty focused unit/regression tests passed (functional geometry/impact,
ball physics, strike/spin, joint policy, rally and replay). Previous
V14 tactical/controller SHA-256 hashes unchanged. Source and reproducible
audit summary committed; full raw data and replays preserved separately.
