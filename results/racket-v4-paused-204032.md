# Racket-v4 paused experiment (204,032 points)

User-requested pause occurred at the next complete batch: update **1,594**, 204,032 points, 299,766 attempted shots. The trainer exited through its graceful checkpoint path. No v4 training process remains active. The full checkpoint is `artifacts/checkpoints/seed47_racket_v4_point_204032.npz` (geometry version 4), SHA-256 `062f9b83eb995195e840b786a4e3c6b19ac3e5f11d3e70ebf2c43c8553e218e6`; the inference-only artifact is `artifacts/seed47_racket_v4_paused_204032.npz`. The 198,400-point checkpoint is retained locally as an earlier exact resume point. The old v3 control finished separately at 1,000,064 points, on main.

## Results

Training diagnostics recorded 489 learner launches at 85+ mph, including 372 terminal in-court unreturned strikes, and zero recorded racket-head-limit violations. These are synthetic training counts across 204,032 points, not the frequency of clean real-world winners. The contextual autoregressive actor learned open-court targeting (96.9% in the position probe, compared to 40.0% at initialization), against-motion targeting (77.6%), and a mean requested pace of 46.6%, rather than the minimum pace seen in v3. In a 256-outcome-per-pairing held-out hard-court tournament, paused v4 won 57.4% versus safe, 52.7% versus deep, 55.1% versus angle, 54.7% versus adaptive, and 76.2% versus its initial random actor. All scores are simulator-specific. Control and v4 used different physics and training priors; no direct competitive ranking across versions is valid.

Unselected, full-noise self-play on 512 standard and 512 broader contact snapshots (seed 12023):

| Metric | Standard | Broad |
|---|---:|---:|
| Mean point attempts | 1.75 | 1.49 |
| Median attempts | 1 | 1 |
| Returned fraction of launched shots | 45.2% | 34.9% |
| Mean launch speed (all strokes) | 43.8 mph | 41.8 mph |
| Mean forehand speed | 51.1 mph | 47.7 mph |
| Mean signed forehand topspin | 2,447 RPM | 1,850 RPM |
| Maximum shot speed | 98.5 mph | 99.7 mph |
| Terminal in-court unreturned strikes at 85+ mph | 1 | 4 |
| Racket-speed-limit violations | 0 | 0 |

For comparison, the final v3 control standard-prior self-play had mean launch 33.7 mph, maximum 51.2 mph and no 85+ mph strikes, mean 1.58 attempts. The v4 improvement is encouraging, but a typical ATP forehand is around 75 mph with approximately 2,700 RPM, so neither model is calibrated professional tennis. The 57 v4 automated tests cover physical and numerical invariants, including a controlled legal ~87 mph forehand, not empirical validity.

### Initial-state sensitivity (paused policy)

A separate 512-point-per-condition paired self-play audit (seed 78231, all full noise) compared independent starts, a centered receiving player, and an illustrative correlated neutral baseline prior:

| Prior | Mean attempts | Median | Return fraction | Mean forehand speed |
|---|---:|---:|---:|---:|
| Independent | 1.62 | 1 | 40.3% | 50.5 mph |
| Center receiver | 2.45 | 2 | 62.8% | 52.0 mph |
| Neutral baseline | 2.66 | 2 | 65.7% | 53.3 mph |

The major short-rally issue is partly the initial independent joint state distribution. A prior over plausible *correlated* players/ball/ready-state positions is needed, not an explicit reward for long rallies. See [the 166,400-point audit](racket-v4-166400-audit.md) for the matched first-shot intervention and fixed synthetic roster speed audit. The receiver's forecast does not guarantee actual contact: even found windows can be missed under imperfect control or perception.

### Selected visual inspection

Three full-noise self-play replays from the paused checkpoint were exported to the shared download viewer: a seven-attempt neutral point (11.36 s, 72.7 mph forehand); a two-attempt point won by a 99.8 mph overhead; and a representative first-seeded one-attempt 40 mph slice winner in an exposed independent state. The first two are selected demonstrations, not representative samples. The viewer displays a blue latest landing, actual contact, recovery target, and racket preparation/relative-head-limit telemetry. Replays are verified against individual simulator transitions; small fused/batched numerical differences can alter the selection length, so observed replay lengths are reported.

## Constraint ledger and next version

**Implemented:** separate visual reaction and racket preparation; local carried preparation/recovery pose; bounded transfer and curved swing (acceleration, speed, radial and vertical clearance, braking), actual strike shell and compact-block feasibility; passive oblique ball/racket impulse with effective mass, normal restitution and tangential friction, coupled speed/spin; height-conditioned topspin clearance and explicit stroke eligibility; learned conditional shot choices; finite body movement and four-dimensional dynamic fatigue. No automatic net correction or tactical reward.

**Still missing or approximate:** realistic joint initial-state distribution (neutral prior is only an evaluation intervention); a learned precontact interception/side/timing decision (current physical planner chooses contact, including a preferred time, so the policy cannot independently wait for an apex or decide to run around a backhand); continuous articulated wrist/elbow/torso/racket orientation and string impact dynamics (v4 is an analytic functional envelope, not a full motion-capture model); empirically calibrated Gaussian error and perception/movement returnability; exact per-player fitted capabilities and individual strategies; across-point energy optimization. Peak contact can advantage preparation/height, but there is no direct reward or learned precontact timing action for it yet.

Next experiment should use a calibrated correlated neutral/attack/defense/stress state mixture and evaluate on realistic neutral points as well as unrestricted state coverage. Improve closed-loop movement/anticipation and introduce an explicit pre-contact intercept choice while retaining physical feasibility and natural errors. Continue to fit pace/spin/height/noise distributions against real tracking with uncertainty. Keep reward terminal win/loss. Preserve this version as our control; no restart is authorized by this pause.

If resuming the exact paused v4 run is later desired, use geometry version 4 with the same config and 6,219 additional updates (128 points each) to reach 1,000,064. Do not resume these weights as an identical run after changing the simulator or state prior. Start a new version/experiment instead.
