# TennisRL hypothesis tree — racket-v6 research sprint

**Baseline:** frozen racket-v5, seed 51, 200,064 points. No weights will be altered while diagnosing it. The outcome to explain is 80.6% slice launches, ~33 mph mean, only one 80+ mph launch in 1,536 random evaluation points, and a selected 103.6 mph forehand ~0.59 m above the hitter's head. We do not prescribe stroke preferences or reward pace. The physical model must make realistic choices available; point wins remain the sole training reward.

## Current tree

```mermaid
flowchart TD
    R["Why does racket-v5 favor slow slices?"] --> M["H1: mechanical accessibility"]
    R --> P["H2: learned policy preference"]
    R --> B["Physical validity"]
    M --> A["H1a: limited preparation — supported"]
    M --> I["H1b: intercept positioning — supported, replicated correction"]
    M --> N["H1c: noise/aim failure — not sufficient in well-prepared state"]
    P --> C["E3: paired point win effect inconclusive"]
    B --> H["H3: excess drive height — corrected"]
    B --> J["H4: endpoint-only joint geometry — insufficient"]
    J --> K["E4: fixed head arc audit"]
    J --> L["E7: independent articulated forward kinematics"]
    I --> T["E6: fresh same-budget learning pilot"]
    H --> T
```

## Tree and pre-registered tests (before measuring)

| ID | Hypothesis / competing explanation | Controlled test | Prediction / decision rule | Status |
|---|---|---|---|---|
| H1 | Drive strokes are mechanically disadvantaged even when well prepared. | E1: same contact, profile, ball, aim, random variate; compare drive vs slice across preparation time, height and effort. | At waist height and 0.65 s, competent low-fatigue drives should produce materially faster legal shots than slices. If <10% of high-effort legal launches reach 70 mph, investigate mechanical capacity/aim before RL. | Pending |
| H1a | Short preparation selectively removes drive feasibility. | E1: 0.25, 0.45, 0.65 s; same underlying snapshot. | Drive feasibility and speed should improve with time. If slice advantage persists at 0.65 s, preparation alone is insufficient. | Pending |
| H1b | Contact mode and planner preferentially position for compact strokes. | E2: freeze policy; count ordinary/compact readiness at sampled and subsequent contacts; compare drive and slice legality conditional on both ready. | A large gap in drive availability after a return (vs initial contacts) implicates intercept controller. | Pending |
| H1c | Inverse impact aiming cannot realize high-pace + appropriate spin shots, or excessively noisy target error produces faults. | E1: compare zero noise vs full noise; track legal launch/landing, actual speed and signed spin by effort. | If high pace fails even without noise, distinguish attainable speed from trajectory/impact mismatch. Do not reduce variance merely to improve learning. | Pending |
| H2 | Learned slice preference remains even when both stroke families are viable. | E3: frozen policy, paired full-point counterfactual first stroke (otherwise same tactical intent and continuation). | If forehand alternatives win more in long-prep, ready states, policy search may be deficient; if slice wins more, environment/relative capabilities remain suspect. Report paired uncertainty, never infer causation from learned frequencies alone. | Pending |
| H3 | Vertical geometry incorrectly equates overhead reach with full-power groundstroke reach. | E1 high-contact cells and explicit gate tests; verify height normalized by body and fatigue/jump. | Groundstroke capacity should diminish above head height; overhead and compact high volley remain available when mechanically appropriate. Use vertical reach as a stroke-family specific constraint, not a global speed reward. | Pending |
| H4 | Endpoint-only IK admits an impossible swing or extra energy. | E4: check timestamped joint/face path, limits and work-energy consistency; compare matched contacts before/after a reduced-order correction. | A feasible endpoint alone is insufficient. Continuous path must obey arm length and rate limits. No claim of full humanoid biomechanics or measured ATP calibration. | Pending |

## Experiment discipline

- E1–E3 are simulator causal interventions, not empirical evidence about actual players. Synthetic priors remain uncertain; held-out observations must eventually be calibrated with tracking/motion capture.
- Match random keys, profiles, incoming ball, position, fatigue, target/recovery for comparisons. A different native spin intention is an explicitly stated part of comparing stroke families; use flat-spin sensitivity as a check. Report denominators including missed contacts and out/net shots.
- Keep baseline code/weights and exact seed; results JSON is immutable per labelled experiment. Only change one mechanism per variant, then rerun identical tests. Do not fit against held-out evaluation seed.
- High-power target: 70–85 mph feasible and credible on well-prepared favorable groundstrokes, not universal; point outcomes, speed, spin, faults, and reachable contact alternatives evaluated jointly. Real-world rates require measured data.
- After isolated mechanics tests, a fresh short pilot against baseline plus frozen historical opposition may test learning. A second 200k run is not justified unless the mechanical acceptance gates pass. No automatic extension.

### Follow-up interventions preregistered after E1/E2, before variant measurements

- **V6-H (H3):** separate drive height limit `standing height + 0.5 × available jump height` from general overhead envelope. This is an intentionally conservative, explicitly provisional geometry prior, not a measured ATP threshold. Test all same E1 cells; waist-height output should remain unchanged and high drives above limit should be rejected, while overhead and high volley geometry remains available. If invalid initial snapshots appear, fix the snapshot consistency, not the limit.
- **V6-P (H1b):** compare original margin controller versus an action-flexibility score adding 0.40 m equivalent margin per additional *ready stroke family* at a candidate contact. Count each family once; no direct preference for drives, shot speed, or winners. E5 uses identical first shot, receiver, noise and RNG under both controllers. Proceed only if drive-ready return opportunity per launched shot improves by at least 5 percentage points, and overall return fraction drops no more than 5 percentage points; otherwise reject intervention or formulate a new hypothesis. Also report conditional ready rates and joint changes with 95% paired confidence intervals. This is a controller experiment, not RL reward shaping.
- **E4 reduced articulated-path audit (H4):** reconstruct the selected terminal swing arc from v5/v6 impact output, exact acceleration/cruise/braking schedule, collision face orientation, and a two-link arm with candidate continuous torso yaw. Derive shoulder, elbow, wrist and racket vectors at 41 time samples, verify link lengths and face-plane geometry, report peak angular rates and collision energy residual. A single feasible contact pose is not treated as proof of a feasible trajectory. Elbow bounds 25–175° and torso rate 4.5 rad/s are inherited from v5; additional upper arm/elbow/wrist velocity thresholds are explicitly sensitivity hypotheses (15/25/35 rad/s), not fitted physiology. This audit is terminal-swing only, dominant arm only (not a true two-arm backhand), and no torque or full-body state is asserted. Do not turn failure of a restricted candidate search into a hard real-world impossibility claim or a new training penalty.
- **E4b (alternative IK hypothesis):** the first audit found rapidly varying elbow/upper-arm angles even when all link-length samples were feasible. This could be real excessive joint demand or an artifact of the restricted grip and elbow swivel reconstruction. Before imposing speed limits, repeat the exact same shots with a broader but bounded continuous yaw, shaft twist and elbow swivel search. Compare best-path peak angular rates and 35 rad/s sensitivity success; unchanged impact and energy are required. This is an offline model search, not a new biomechanical training constraint.

### E6 limited fresh-learning pilot (pre-registered before training)

The V6-H test exactly preserved the waist-height cell and rejected high drives, and V6-P passed its acceptance gate independently on seed 73119. Use these two changes together in a new 100 × 128 = 12,800-point pilot, matching v5 seed 51, model, population, hyperparameters, opponent schedule, randomization, noise and terminal reward. It is a learning experiment—not a physically validated biomechanical agent. Compare native-world held-out results with the **same-budget** v5 checkpoint and also evaluate frozen final-v5 policy in v6 world as a diagnostic. Report stroke distributions, speed, legality/rally length, unresolved points and racket budget. Do not extrapolate to 200k merely from a single successful example. Do not promote the articulated audit into the training dynamics until its trajectory/velocity assumptions pass independent validation.

## Results ledger (append-only)

| Test | Result | Inference / decision |
|---|---|---|
| E1 / H1, H1a, H1c | 96 paired low-fatigue players per cell. Waist-height, 95% intent, full noise: 0/96 legal FH and 55/96 legal slices at 0.25 s; at 0.45 s, 93/96 legal FH averaging 79.6 mph (80 ≥70 mph), compared with 55/96 legal slices averaging 51.2 mph. At 0.65 s, 93/96 legal FH, 79.7 mph. Zero noise at 0.65 s: 96/96 legal FH, 80.0 mph; 61/96 legal slices. | Reject broad H1 and H1c as sole explanations for well-prepared drives; support H1a. Do not inflate drive speed or reduce noise. |
| E2 / H1b | Frozen v5: initial groundstroke ready for drives 87/90 (96.7%), subsequent groundstroke 19/112 (17.0%). Both families ready 87 initial and 5 subsequent. Slice chosen in 84/87 and 5/5 respectively. | Strong evidence of accessibility bottleneck and distinct learned preference. |
| E3 / H2 | 96 ready paired states; drive intervention won 52 (54.2%), slice 59 (61.5%); paired difference −7.3 pp, 95% CI [−19.7, +5.1]. | Inconclusive: no evidence that replacing the frozen policy's slice choice by a forehand alone improves point wins. Cannot distinguish underlying opponent tactics and relative execution here. |
| V6-H / H3 | At height 1.31× standing height, full noise, 0.65s, high-effort FH: v5 legal 90/96 (70.8 mph average); height-only variant 0/96. Waist-height 93/96 at 79.7 mph identical. Explicit high-volley and overhead geometry tests pass. | Retain separate provisional drive height envelope, not an arbitrary speed clip. |
| E5 / V6-P | 487 matched launches, seed 36119: drive-ready returns 9.86% → 66.12%, paired Δ+56.3 pp [51.7,60.9]; total return 78.23% → 84.80%, Δ+6.57 pp [3.84,9.30]. Seed 73119, 487 launches: drive-ready 9.24% → 66.32%, Δ+57.1 pp [52.50,61.67]; total return 73.92% → 84.39%, Δ+10.47 pp [7.26,13.69]. The exact launch arrays and launch flags matched. | Retain flexibility intervention; replicated direction and passed pre-registered gates both times. |
| E4/E4b / H4 | 32 waist-height high-effort FH launches, all with a geometrically valid sampled dominant-arm path, no impact energy creation. Restricted yaw/shaft/elbow search median peak upper-arm 110.7 rad/s, elbow 66.4; expanded pose search 36.9 and 47.4 rad/s. At 35-rad/s sensitivity, 0/32 → 2/32 pass. | Endpoint-only IK is not enough. Expanded pose freedom matters, but most forehand paths still have high joint-rate demands in this approximate audit. Do not gate simulation on unvalidated rates. Need joint-control model with time-varying grip/arm pose, torso/pelvis and shoulder translation, coordinated angular acceleration and measured rate/torque constraints. |

Raw experiment data: `results/hypotheses/` (gzip-compressed JSON for larger tables; extract with `gzip -dc`). Every row is tied to a deterministic seed and code in `tools/hypothesis_*.py`.

### H4c: data-anchored forward articulated model (pre-registered)

Landlinger et al. (2010), [Key factors and timing patterns in the tennis forehand](https://pmc.ncbi.nlm.nih.gov/articles/PMC3761808/), [Table 1](https://www.jssm.org/mobile/ShowTable.php?TableId=table001&jid=jssm-09-643.xml), gives elite sample (n=6) mean peak angular velocities: pelvis 540.5±40.5 deg/s, trunk 745±82.1 deg/s, shoulder internal rotation 793.7±83.0 deg/s, elbow extension 277.5±95.9 deg/s, and horizontal racket head 33.1±2.4 m/s. Another [study](https://pubmed.ncbi.nlm.nih.gov/21309302/) reports elite shoulder translation 2.0 m/s at contact. These are averages, not universal hard limits; the audit's upper-arm vector rate is not identical to shoulder internal rotation. Elbow internal-angle change is more directly comparable in magnitude, but peak extension and peak flexion need not be equal. The [biomechanical scoping review](https://pmc.ncbi.nlm.nih.gov/articles/PMC10434869/) supports coupled trunk/arm/racket motion rather than a prescribed identical head arc.

**E7:** test an independent forward kinematic chain whose state is joint angles and velocities (pelvis yaw, thorax relative rotation and tilt, pelvis height, shoulder 3-axis rotation, elbow flexion, forearm pronation, wrist flexion/deviation). Recover target racket-head position, face orientation and terminal velocity from matched simulated forehands; solve a bounded joint pose and velocity, then reconstruct a continuous acceleration segment from rest. Data anchors above are used as mean + 2 SD sensitivity limits on the comparable axes; other rates and ranges explicitly provisional. A feasible counterexample to an impossible fixed shoulder path supports the missing kinetic-chain hypothesis. Failure to find a path does not prove human impossibility. Criteria: ≤2 cm contact position error, ≤5° face error, ≤0.5 m/s contact velocity error, bounded joint positions/rates at all samples and adequate remaining prep time including ready-to-takeback transfer. Report failure modes and exact solver tolerances; do not alter training or calibrate on these examples. The current chain is one arm and terminal swing, with no joint torque or bilateral grip dynamics; it is not yet a production dynamics engine.

**E7b:** the first forward-chain fit achieves the exact endpoint but can demand excessive proximal segment speed. Apply Landlinger Table 1 peak *horizontal* segment-speed sensitivity budgets (elite mean + 2 SD: shoulder 3.8, elbow 7.5, wrist 12.6 m/s) at the endpoint and verify them over the sampled trajectory; report outcomes on the same held-out E7 targets. This tests the alternative explanation that extra degrees of freedom just move the unrealistic speed into the proximal segments. These are small-sample descriptive bounds, not hard physiological maxima.

| Test | Result | Inference / decision |
|---|---|---|
| E7 / H4c | 12 matched forehand terminal states, all bounded pose/velocity fits passed. Some horizontal proximal speeds exceeded the literature sensitivity budgets. | Endpoint agreement alone still insufficient; run E7b. |
| E7b / H4c | 12/12 fitted after adding horizontal proximal speed budgets; 11/12 original and reconstructed launches landed legally, including 80.5 and 89.9 mph. Maximum contact position error 0.011 mm, face error 0.0175°, terminal velocity error 0.000002 m/s; maximum reconstructed ball-velocity deviation 0.000183 m/s. Peak horizontal shoulder/elbow/wrist speeds ≤3.761/7.269/12.587 m/s. All collision energy changes negative. | Supports existence of a more plausible *kinematic* chain for these synthetic cases, not proof of physical human realizability. The rate budgets mix measured descriptive anchors and provisional axes. Complete takeback, bilateral hand linkage, joint torque/work constraints, ground reaction forces, clinically plausible joint ranges and held-out real motion data remain required before integration. The prototype stays offline. |

The E1 baseline and E5 intervention preregistrations were committed locally before measuring (commits `350aeee` and `b00694f`); this remote branch was created after the initial results and publishes that evidence together. Future hypothesis tests should also publish the pre-registration commit remotely before data collection.

### E8: first-shot payoff under equal tactical intent (pre-registered)

E6 improved the same-budget rally, return and pace metrics, but slices remain dominant. On a fresh held-out seed 36129 with 128 low-fatigue neutral forehand-side snapshots, compare native-spin drives (+0.4) vs slices (−0.75), same landing target (10.4 m deep, 1.7 m lateral), recovery, profiles, RNG, continuation with the frozen v6 pilot, at 0.25 vs 0.65 s preparation and 0.74 vs 0.95 effort. Report launch legality, point win, speed, and paired win differences across resolved pairs. If a well-prepared drive gains >5 pp and the paired CI excludes zero, favor the policy-learning hypothesis for that cell; if the difference is negative or inconclusive, do not claim that a drive-only bias is justified. The fixed target is a limited tactical intervention and does not identify the global optimal shot type. No new training or reward change.

### E6 and E8 completed learning/strategy results

| Frozen checkpoint and environment | Mixed-prior mean attempts | Mean launch mph | Slice proportion | Return fraction | Drive launches | Racket infeasibility |
|---|---:|---:|---:|---:|---:|---:|
| v5 at 12,800, native v5 | 2.22 | 33.28 | 96.2% | 76.4% | 8 | 24.3% |
| v6 at 12,800, native v6 | 2.68 | 39.17 | 94.1% | 84.4% | 29 | 20.8% |
| v5 final at 200,064, native v5 | 2.65 | 33.10 | 81.9% | 77.2% | 31 | 15.0% |
| v5 final at 200,064, evaluated in v6 | 5.55 | 32.59 | 88.5% | 90.9% | 173 | 5.5% |

Each row evaluates 512 synthetic mixed-prior points, full noise, seed 12023. The v6 pilot finished 100 updates, 12,800 points and 25,329 attempts; 24 learner launches reached 80 mph, 13 reached 85 mph, zero racket budget violations. Held-out 1,536 points contained **zero** 80+ mph launches (2,734 total launches, 2,568 slices); no unresolved pilot points. Frozen old v5 in new v6 had 2.73% unresolved mixed-prior points at the 24-shot cap, so its increased mean is right-censored. The v6 pilot improved pace and return reliability at equal compute *points*, but has not learned credible professional forehand strategy. The v6 controller requires more computation per point.

**E8: matched payoff, 128 resolved pairs each, v6 pilot continuation.** `legal` in the artifact means launched with no immediate out/net loss in the first exchange, including legal interceptions before a first bounce (not necessarily a measured landing).

| Prep | Effort | Drive wins | Slice wins | Paired drive advantage (95% CI) | Legal drive mean mph |
|---:|---:|---:|---:|---:|---:|
| 0.25 s | 0.74 | 0/128 | 63/128 | −49.2 pp [−57.9,−40.5] | none |
| 0.25 s | 0.95 | 0/128 | 46/128 | −35.9 pp [−44.3,−27.6] | none |
| 0.65 s | 0.74 | 83/128 | 63/128 | +15.6 pp [+6.8,+24.4] | 70.6 |
| 0.65 s | 0.95 | 90/128 | 47/128 | +33.6 pp [+23.6,+43.6] | 79.9 |

E8 decisively supports H1a and **conditionally supports H2** for the tested neutral state and fixed target: the better first-shot decision reverses with preparation. The old contextual multinomial policy does observe a discretized prep time, but it does not directly represent each stroke family's ready/feasible status; the selected categorical features also omit incoming bounce count despite its presence in the raw observation. This creates the next falsifiable hypothesis **H2a (state aliasing)**: expose stroke eligibility, readiness margin, contact geometry and bounce count explicitly, and mask *provably infeasible* stroke choices during sampling, log probability, entropy and PPO. Compare against the same seed and points with an unchanged action reward and fixed world; masked and unmasked policies must both retain all feasible actions. Do not remove feasible slices or fix a target stroke proportion. A separate H2b exploration hypothesis should be tested only if H2a does not improve conditional tactical probability. Neither intervention has been implemented or trained in this sprint.

### Next scientific gate

Keep the height/positioning interventions. Integrate the articulated model only after joint trajectory validity and computational costs are tested with held-out measured motion; first complete the takeback and two-hand linkage and constrain energy/torque and foot-ground dynamics. Before another 200k run, test the readiness-aware policy using a short paired pilot. Do not declare the human model calibrated from synthetic success.

### E9 — exploratory height-only preparation sensitivity (no training change)

See [stroke preparation versus height](stroke-preparation-height.md). The reference 1.83 m player has 63 fitted cells across 80 stroke-height combinations (14 excluded by current geometry, three unresolved). A neutral ready pose and per-coordinate rate-transfer bound were added to the offline timing calculation. Typical modeled estimates: forehand ~0.40 s, one-arm backhand proxy 0.41–0.46 s, slice 0.26–0.34 s, compact forehand volley 0.23–0.27 s, overhead ~0.55–0.59 s. Literature timing definitions differ; these are not empirical human minima or calibrated play constraints. The weak height slope for many strokes is itself a hypothesis to test, not a result to force into a stronger curve. No policy or dynamics edits.

### E9b — eye-level initial racket correction

User identified that the E9 ready position should be centered and eye-level. Controlled rerun with head at 1.7019 m for reference 1.83 m player, centered grip and 15° forward shaft tilt, otherwise same conditions. Low forehand prep changed from ~0.40 to 0.46 seconds; low volley from ~0.24 to 0.27. Higher forehands ~0.41, overhead ~0.54–0.56. This supports ready-pose dependence, and does not establish calibrated timing. See [E9b details](stroke-preparation-height.md#e9b--corrected-eye-level-central-ready-position). No training changes.

### E10 — eye-level readiness and policy state representation, scale gate

User requested E9b timing integration and explicit margin features in a new training run. See [racket-v7 preregistration](racket-v7.md). Joint intervention: eye-level ready pose, interpolated provisional motor time by stroke/height with origin/fatigue correction, ten continuous preparation margins and incoming bounce status in policy. Fresh same-seed training, unchanged point-win rewards. Evaluate at 1M; if >50% of unselected held-out launches are slices, resume to 5M and re-evaluate. No further experiment if still slices until diagnosis. V6 remains the control; attribution among the joint changes requires a later controlled ablation.

### E10a — learning-rate diagnostic at 38,400 points (live run unchanged)

Configured Adam LR 0.0008, four full-batch PPO epochs, clip 0.2, entropy weight 0.012. Live updates 1–25: mean post-update approximate KL 0.01344, clip fraction 21.6%, entropy/head 1.441 nats, slice selection 27.8%. Updates 201–300: KL 0.00169, clip 0.92%, entropy 0.245 nats, slice selection 94.2%. Win rate ~52.3%, groundstroke launch fraction 2.5%. This is rapid initial policy movement followed by a concentrated policy, not evidence that the LR was too small throughout.

Matched one-update sensitivity from immutable update-300 checkpoint, identical sampled 128-point batch (162 eligible learner decisions), optimizer and initial weights: LR .0004/.0008/.0016/.0032 yielded approximate KL .000154/.000636/.002537/.009409, clip 0/0/1.9/16.0%. At matched waist-height, 0.65-s prep probes, explicit slice-head probability before update 98.66%; after variants 98.69/98.71/98.75/98.84%. Increasing LR moved the sampled objective faster in the same direction; does not establish long-run outcome. Low-prep explicit slice probability 51.1% is not realized stroke frequency because auto may choose slice. Strong evidence exploration/representation/payoff needs investigation rather than blindly increasing LR. Preserve the preregistered 1M/5M run unchanged. Raw report `results/hypotheses/v7_lr_probe_38400.json`; reproducible script `tools/hypothesis_learning_rate.py`.

### E10b — numerical backend optimization

See [compute optimization](v7-compute-optimization.md). Active sorted groups of eight achieved 52.95 vs 11.98 points/s on 768 paired points. Initial intentions/launch/contact flags identical, 1.30% eventual winner disagreements (non-bitwise float32 computation), no racket-speed violations, mean rally delta +.0195. Passed declared tolerances. Keep evaluation on original backend; training can continue using the same full checkpoint on the faster backend, with a documented numerical fork rather than claiming exact trajectory identity. No simulator rule, policy architecture, reward, or hyperparameter change.

### E11 — covariance and pace-dependent execution (diagnostic)

See [V7 execution noise audit](v7-execution-noise.md). At 95% effort, fixed well-prepared default forehand target lateral SD 0.508m (20 in), depth SD 0.762m; covariance determinant 2.30× the 22% effort cell. Forced normal-topspin forehands in a matched low-fatigue population are feasible (~79 mph) with full or zero noise. Near-line high-effort outs decrease from 28 to 8/252 launches when only lateral SD is multiplied by .30; depth, pace, spin and Bernoulli contact failures unchanged. This supports lateral spread sensitivity but not the empirical validity of the new SD or a causal effect on learned tactics. Frozen 422,400-point actor at zero noise still has zero ≥80mph shots and 80% slices (full noise 58.3%): removing noise at evaluation alone does not change learned preferences. Live training and 1M/5M gate unchanged; test axis-specific calibration and matched training in a new hypothesis branch.

### E12 — axis-specific lateral placement prior, fresh matched V8 training

See [V8 preregistration](racket-v8.md). V8 reduces lateral SD independently (base ×.37; lateral effort coefficient .05 versus .35). Default well-prepared high-effort forehand ~.156m lateral SD, while depth/pace/spin uncertainty, miss probability, fatigue, physical limits, and reward remain unchanged. Same seed/population/PPO and staged8 as V7; fresh weights. V7 paused at 792,192 because it had already exceeded 500k; verified 499,200 and 502,400 comparison checkpoints retained. V8 inherits the 1M/5M evaluation gate. This joint two-parameter lateral model is a causal training hypothesis, not an established measurement of elite accuracy.

E12 final: V8 passed the 1M slice gate (19.42% of 1,921 launches in 1,536 held-out points, 1,000,064 training points). No extension to 5M. Mean launch 48.54 mph, FH/BH 54.12 mph, 18 ≥80mph, zero racket-budget violations. Average attempts only 1.40; receiver behavior and extreme speed remain validation targets. See [final gate](racket-v8.md#final-1m-gate--passed).

### E13 — split-step motor onset and plant/reorientation (proposed mechanics, sensitivity only)

V8 replay #2 (mixed-prior seed 74129, case 264/512) was a 47.64 mph backhand that missed a receiver strike shell by .0394m despite forecast feasibility and .830s positive preparation margin at closest approach. Receiver started at (10.331,-.185)m with velocity (.340,.430)m/s, drifted opposite the desired lateral direction during its .219s wait, then curved behind and braked near intercept. Effective acceleration 5.88m/s², turn rate 6.84rad/s, maximum speed 6.59m/s; observed peak speed only 3.98m/s. Receiver motion is not an RL action: `advance` and `forecast_intercept` are fixed control laws. More points cannot learn a split-step under the current action space.

Matched single-case sensitivity, same launch and flight randomness: baseline did not contact; shortening motor-onset wait by 43.6% (.219→.124s) produced contact at 1.408s; doubling turn rate alone did not; raising acceleration 20% alone produced contact at 1.425s. These hypothetical perturbations change forecast and actual movement consistently, and are not a calibrated split-step, nor population-level evidence. Results `results/hypotheses/v8_case2_motor_sensitivity.json`, reproduce with `python -m tools.probe_split_step_sensitivity --model runs/racket_v8_scale/checkpoint_07813.npz --out case2.json`.

Research anchors: [Nieminen et al. 2014](https://doi.org/10.1080/17461391.2013.785598) nine skilled male players, simulated light-cue task 13.1% faster over 2.7m with split-step, chiefly 43.6% earlier force onset; [Uzu et al. 2009](https://doi.org/10.1080/02640410903233222) total task time 764 vs 868ms with/no split; early landing can trade response errors for speed; [Filipčič et al. 2017](https://doi.org/10.1515/hukin-2017-0011) 8,545 observed split-steps, split used 82.9% of cases, context-dependent speed; [Mecheri et al. 2019](https://doi.org/10.1080/02640414.2019.1609392) serve-return landing ~152ms after impact, role of stiffness, timing and anticipatory information. These are task-specific, not direct maximum horizontal acceleration calibrations.

V9 hypothesis: represent split-step/foot-plant phase and preload as independent-state dimensions (no history requirement), distinguish information acquisition from motor initiation, use a finite-rise transient push-off force bounded by traction, energy, fatigue, maximum velocity and direction/stance, and make the intercept forecast use the same physical reachable set. Do not guarantee every reception or erase errors. Test on stationary/moving/neutral/exposed first contacts with immutable V8 policy and paired keys, report legal contact windows, failure categories, time-to-intercept, movement limits and return fraction stratified by prior; compare onset-only, plant/push-only and joint variants before training. A low-level movement controller can eventually learn split timing/footwork choices if mechanically available and observable prior to contact. Keep V8 completed weights untouched.

### E14 — common mass-normalized split-step pulse (V9 prototype, not trained)

See [shared split-step pilot](racket-v9-split-pilot.md). One common triangular landing force curve, synchronized landing clock, separate shoe friction, mild m^(-1/3) muscular acceleration effect and fatigue, motor onset credit separate from racket preparation. No articulated body or extra integration loop. The initial proposal to cap ordinary running by static μmg was rejected as a confound. Isolated boost + onset compared with frozen V8 on 1,536 matched points: first-return 27.28→31.07% (+54 net contacts), overall return 31.84→36.31%, attempts 1.390→1.473. Six replication seeds show +31/718 first launches. No first action/launch-flag differences or racket-budget violations. Physics steps/s −5.5%; points/s −11%, partly from longer rallies. Provisional constants, not empirical fits. V8 unchanged; V9 experimental mode not enabled for training.

### E15 — fresh V9 training to 200k

User authorized the joint shared split-step prototype from E14. Same seed, population, action heads, point-win reward, PPO and staged8 as V8; train to 200,064 points then stop irrespective of slice share and evaluate native V9 on 1,536 held-out points. Preserve V8 and V9 weights separately. No 1M/5M extension without a new instruction.

E15 result: V9 stopped at 200,064 with held-out return fraction 45.54%, mean attempts 1.662, slice share 16.84%, 25 ≥80mph launches and zero racket-budget violations. V8 final 1M return fraction 32.22% but different training budget; equal-budget trailing training attempts 1.610→1.886. Defensive return improved in this synthetic run; still short points. See [E15 outcome](racket-v9-split-pilot.md#e15-outcome--stopped-at-200064-points).

### E17 — longer active first-stride propulsion, frozen V9 test

See [V10 first-stride candidate](v10-first-stride.md). Extend shared first-drive envelope from .12s triangular to .26s rise/hold/decay; retain original landing pulse, peak muscle limit, motor timing, ordinary running, mass/fatigue and traction. Independent 1,536-point matched audit, same first actions/launch flags: 576→648/1,460 first returns (39.45→44.38%; gains 97 losses 25), overall returns 44.95→48.90%, zero racket limit violations, virtually unchanged physics steps/s. Paired replay includes rescued 55mph shot (one→six shots), both-contact chase and lost prior return. No training until user approves.

### E18 — V10 fixed five-million-point training

User approved the tested E17 active first stride. Fresh matched seed-51 multinomial PPO, same reward, physics apart from E17, fixed intercept controller and recovery action space. Test whether additional self-play with greater defensive reach leads to more effective tactical play; audit at 5,000,064 points (1,536 held-out points). No slice-based early stop. Preserve V9. Forward-vs-backward interception remains a future learned-action hypothesis, not behavior directly optimized in E18. See [V10 protocol](v10-first-stride.md#e18--approved-fixed-five-million-point-training).

### E19 — learned receiver controller (parallel V11, frozen tactics)

Hypothesis: selecting interception timing, hitting side, and running versus settling conditional on the incoming trajectory improves point-winning probability beyond the fixed V10 planner. Use a distinct 19-intent contextual multinomial PPO policy: default V10 or 3 timing/depth preferences × 3 hand preferences × 2 movement modes. The receiver sees the realized outgoing ball state and current visible positions, own body/fatigue, and environment, not the hitter's intended shot or future state. Intent selection occurs before flight; reaction, preparation, narrow reach, traction, acceleration, spin, and stochastic execution remain enforced. The running option uses a non-stopping reach forecast and does not target zero speed at the planned contact, but remains mechanically bounded. Intent preferences are soft, and feasible fallback is allowed. No intermediate rewards.

Freeze the V10 tactical checkpoint at 329,600 training points for both sides (saved with hash); only controller weights update. Against fixed V10 receiver and historical controller snapshots (45% after 20 updates), seed 51, 44 profile population, randomized world, mixed synthetic starting states, 128 points/batch, 4 PPO epochs, same learning rate, 24-attempt horizon, staged groups of 8. Run 7,813 batches = 1,000,064 points in parallel with E18. Audit identical initial points and random keys against fixed V10 on 1,536 held-out points; assess wins, returns, forward contact, moving contact and racket violations. This tests controller intent learning, not full neuromuscular control or joint tactical retraining. The exact outgoing ball state is an idealized observation prior to existing reaction/perception error; later calibration must incorporate noisy measurements. Both experiments retain separate checkpoints.

#### E19 interim: receiver intent collapse and causal diagnostics

V11 at immutable 854,400-point checkpoint (SHA-256 `7aad8bf8a6895b7904a8e20ae8448b2a7da7ac2b59b848d13bc06cba5b2c6e19`), independent model/backup match. In recent ~64k training points before this checkpoint, two balanced/settle intents dominated (>99% including minor alternatives); run-through <0.3% and entropy ~0.12 nats of log(19)=2.94. Training versus fixed controller ~51.3% mean across batches, not held-out superiority. Actual contact speed ~1.3 m/s, forward displacement on successful reception ~29%. Distinguish contact opportunity from launched reply and point win, and intent from executed hand and movement.

**H19a (timing-gate confound):** default intent 0 and balanced/either/settle intent 7 have identical forecast scoring, stopping reach and movement; only default permits immediate prepared volleys before the planned window. In 476 identical realized first launches (512 mixed synthetic states, seeds 37410–37413), both returned 212/476, with two differing terminal times and one fewer volley in intent 7; identical forecast arrays. Balanced/backhand/settle returned 213/476, 172 launched replies vs 167 default. This does not establish broad superiority or a meaningful observed backhand preference. Treat opportunistic volley acceptance as a separate future action/ablation, not a hidden consequence of other intents.

**H19b (unpaced run-through):** all nine V11 running intents returned only 40–61/476 compared with 202–213/476 for stopping intents, despite finding 299 forecast windows vs 150 stopping. For balanced/either/run, 40/476 contacts, 23 gained and 195 lost relative to default; 261 of 299 forecast-feasible cases missed. The receiver seeks max axis speed toward a fixed target with no deadline pacing; it can arrive early, cross the narrow shell before the gate, and reverse. Movement-only test from rest toward 2 m target at T=1.2 s: unpaced run x=3.646 m, speed 1.14 m/s vs settling x≈2 m and speed≈0. Timed prototype x=2.000 m with speed 1.844 m/s. This establishes a controller design defect, not that running strokes are bad tennis.

**H19c (state representation):** existing features omit explicit racket origin, preparation margins and feasible forecast window descriptors; frozen tactical policy may also be underprepared for the new receiver states. Potential handedness asymmetry in learned coefficients requires mirror-controlled audit, because preferred-handed stance is a soft planner bonus, not observed shot hand. Do not change these together with H19b.

Independent AI analytical perspectives (coaching tactics, biomechanics, RL/statistics), not real human expert consultations. Literature: [Giles & Reid (2021), Applying the brakes in tennis](https://doi.org/10.1080/02640414.2020.1816287), 18 professionals across running forehand entry speeds 1.4–4.3 m/s with speed-dependent mechanisms; [Conde Ripoll (2022), ITF coaching review](https://itfcoachingreview.com/index.php/journal/article/download/356/984), 498 selected attacking forehands with forward momentum, six footwork patterns including on-the-run (8%, not a target for all returns); [Cant (2020), tracking analysis](https://vuir.vu.edu.au/42175/1/CANT_Olivia-thesis_nosignature.pdf), topspin contacts averaged 0.06–0.23 m before post-bounce apex, incoming landing depth important; [Armstrong et al. (2025)](https://pubmed.ncbi.nlm.nih.gov/39808394/), peak speed/braking/reacceleration higher in higher-ranked players in lateral end-range movements. Evidence supports context-dependent moving strokes and realistic braking, not prescribing an action frequency.

#### E20 candidate — time-synchronized run-through primitive, matched perturbation

Change only running intent movement command: receding target approach speed solves accelerate/brake-then-cruise to planned contact time in projected 1D; cap by existing axis speed, retain force, traction, turning, fatigue and actual 2D integration. Non-running and default intent behavior unchanged; preserve V11 timing gate for causal isolation. Timing forecast still uses reachable-distance bound, not a 2D exact arrival solver. When unreachable, bounded feedback may still fail. No reward or action-frequency constraint. Test all 19 intents on identical initial states, same launched ball and random keys (V11 vs mode 1); require unchanged settled behavior and convincing improvement in running receipts without physical limit violations before fresh same-seed V12 training. Retain timing-gate and richer-observation alternatives as separate hypotheses.

E20 matched first-flight result (same 476 launches): all 10 default/settling modes have identical recorded physical fields, forecast time/target/hand, contacts and reply-launch counts; all nine run modes retain identical forecast windows but contacts improve 40–61 → 271–278 (57–58% per launch). Balanced/either/run converts 40→278 contacts (239 gains, 1 loss), 30→242 frozen tactical reply launches, 31→253 contacts above 2 m/s, forecast-feasible misses 261→23 of 299, mean contact time 1.383 s versus planned time 1.367 s averaged across launches (different denominators; use per-case paired timing for exact error). New mean contact speed 3.794 m/s, 67 forward-displacement contacts, 60 forward-velocity contacts, 167 rising post-bounce contacts, 25 volleys. Six additional otherwise-out balls were intercepted, so contact-rate improvement alone is not point-win superiority. Full-point controlled forced-intent assessment separately tests this. Independent code review and four timed-arrival numerical/constraint tests passed. Source `tools/probe_controller.py`, aggregate reports `results/hypotheses/v11_intent_sweep.json` and `results/hypotheses/v12_timed_intent_sweep.json`. Raw per-flight arrays retained locally.

E20 independent whole-point forced-intent pilot, seeds 40211–40214 × three priors, 1,536 paired episodes, same frozen V10 tactics and fixed opponent: V12 timed intent 8 vs action 0 gains 115, loses 50, net point-win delta +65/1536 = +4.23 pp (paired bootstrap 95% interval +2.60 to +5.86 pp; exact McNemar p=4.51e-7). This is performance in the simulator on held-out states of the same synthetic player population and hard-court audit; not external validity or a learned V12 result. See `results/hypotheses/v12_forced_timed_point_audit.json`. Verified three replay pairs of forced intent 8 (rescued reception, both receive, and lost reception; same first launch/keys, actual step-record equality). A failure is retained rather than only showing success.

#### E21 — V12 isolated fresh learning, 1M

Based on E20's independently matched evidence, train fresh same-seed controller weights with `--timed-run`, unchanged 19 intents, feature map, timing gate, frozen 329,600-point V10 tactical policy, original point-win reward, player population, training priors, learning rate, opponent bank, batch/chunk and 24-attempt horizon. Fixed 1,000,064 point target; audit 1,536 matched full points against default (paired discordance additionally recorded). Preserve V11 and V10 independently. Launch on the validated interim mechanistic and forced-intent evidence while V11 finishes its fixed target; report E19 final outcome separately. Hypothesis: the repaired running primitive enables meaningful conditional use of moving interception; assess held-out win/return rates, intent diversity, actual contact velocity/displacement, outgoing shot effects, and possible overuse or physical artifacts, not a target running percentage. Further interventions (volley gate, handedness symmetry, preparation-aware features, joint tactical/controller learning) remain separate branches.

Regression testing: timed-arrival (4), first-stride (4), split-step (5), controller-policy (2), player (5), and physics (10) unit tests passed. Existing generic no-noise replay regression `test_replay_matches_unrecorded_point` fails identically in untouched V11 and V12 (recorded vs fused scalar velocity difference 0.04089 m/s near rest; same exact arrays in both). Not attributed to E20. Do not relax verification tolerances; all exported curated controller replays have passed recorded/unrecorded state and contact/step checks, with first-flight cross-pair verification. Future work: diagnose near-zero-direction/fused arithmetic sensitivity in generic replay independent of training.

#### E19 final result — V11 completed 1,000,064 points

Exactly 7,813 batches and zero logged racket-speed overlimits. Final immutable checkpoint SHA-256 `d4e89f43d3f08b66ecbb21ad2d4af4f500009741f446e2b62284389dc685f4b7` verified identical to local/latest and named/latest mirrored files. Native V11 automatic 1,536-point audit (512 each standard/mixed/stress, same frozen 329,600-point tactical policy and fixed receiver opponent): control 777/1536 wins (50.586%), learned 799/1536 (52.018%), +22 net (+1.432 pp). Contact per launch 444/1035 (42.90%) → 433/1035 (41.84%); moving contacts (>2 m/s) 68→66; forward-displacement contacts 130→130. Gain by prior 6/13/3 net wins. No racket-speed violations; no evidence of improved movement from the aggregate. Last 64,000 training points: 46,113 receiver decisions, 42.61% contacts, mean per-batch win vs fixed 51.59%, mean entropy .154 nats. Action distribution 55.86% balanced/either/settle, 37.24% balanced/backhand/settle, 6.73% default, <0.04% running. At final checkpoint exact evaluated mixture across the earlier 476 first launches: 19.43% default, 51.98% balanced/either/settle, 28.52% balanced/BH/settle, 0.034% running. Weighted first-contact rate 44.53% vs default 44.54%, weighted next reply launch 36.43% vs 35.08%; mean contact time 1.586 s, contact speed 1.587 m/s. Not a statistically independent holdout from previous mechanistic sweep.

In final policy probabilities, backhand bias was 41.6% on slow launches (<18 m/s), 10.5% on fast (>30 m/s), 32.3% for right-handed vs 0.1% for left-handed receivers. Under mirrored feature reflection (including handedness and axial spin), mean total variation in action probability was 0.785. This is strong evidence of policy non-equivariance, not a proven mirrored trajectory failure: frozen tactics, sampling and true asymmetry need a matched mirrored full-physics test. Register H19d mirror-canonicalization/augmentation as its own future controlled intervention. Raw aggregate `results/hypotheses/v11_final_audit.json`, policy mixture `results/hypotheses/v11_final_distribution.json`.

E19 paired rerun on the original audit seeds exactly reproduced all automatic audit aggregate counts, now recovering paired outcomes: 24 gains, 2 losses, +1.432 pp, paired bootstrap 95% interval +0.846 to +2.083 pp, exact McNemar p=1.05e-5. Thus meaningful but small improvement in simulator point win probability despite essentially unchanged first-flight reception and slightly fewer pooled contacts; no evidence of learned running motion. Statistical interval is conditional on these trained policies and held-out synthetic points, not across training seeds or real players. Four final-checkpoint replay pairs recorded and verified (seed 66103, 236 first launches in 256 sampled states; one rescued, one lost, both-return, both-miss); one candidate rejected by strict replay velocity check. Aggregate `results/hypotheses/v11_final_paired_audit.json`. V12 launched and independently hash-verified; no modifications to V10.

#### E21 final — learned timed interception at 1,000,064 points

V12 completed all 7,813 batches, final checkpoint SHA-256 `00bb44a369475241ccad99bbf053526ae2c3d2f27fff8c2ab18c6018fe447f65` verified against its mirror. Native matched 1,536-point audit, same seeds/priors/frozen tactics as E19: fixed controller 777 wins (50.59%), learned V12 908 (59.11%), +131 net (+8.53 pp); paired gains 159, losses 28, bootstrap 95% interval +6.84 to +10.22 pp, exact McNemar p=1.97e-23. Native V11 was 799 wins (52.02%). Contact fraction 444/1035 (42.90%) → 554/1065 (52.02%), moving contacts above 2 m/s 68→448, forward-displacement contacts 130→245, zero racket-speed overlimits in training and audit. Wins by standard/mixed/stress prior: 294/333/281 versus control 267/254/256. Final 100 training batches: 99.97% run-through intent share (52.17% balanced/either/run and 47.39% balanced/backhand/run), mean successful contact speed 3.55 m/s; entropy .049 nats, mean per-batch win against fixed 61.29%. These are promising conditional results but near-universal run-through selection is a new hypothesis to investigate, not proof of realistic human footwork. Distinguish running intent from actual contact speed; validate movement-conditioned execution, mirror invariance and independent profiles/surfaces before jointly training tactics. No changes to V10. Aggregate `results/hypotheses/v12_final_audit.json`.

E21 qualitative replay check: native final V12 learned controller applied to both sides, same frozen V10 tactical weights, 384 independently seeded synthetic states (seed 77319), 353 first launches, 213 learned first contacts, 64 gained over fixed. Selected six verified complete points with actual recorded substeps: 72.2 mph wide chase/14.4 mph receiver at contact; 7.13 m forward depth change/13.3 mph contact on a short ball; routine 49.2 mph ball with only .31 m displacement and 1.9 mph contact followed by a nine-shot rally; 96 mph unreturned overhead; rescued defensive 8.02 m chase in a four-shot rally; eight-shot exchange. These are curated, not population estimates. Conditional running intent does not imply full-speed contact; low-displacement case directly refutes literal sprinting on every ball. One numerically inconsistent candidate was rejected, as before. Reproduce with `tools/replay_learned_controller.py` using final controller and frozen tactics. No physics or training modifications.

### E22 preliminary — foot-plant impulse, traction-dependent braking, and early settling (no training change)

User observed slow split onset, continued post-contact body motion even on hard court, and running approaches on balls with time to establish a hitting stance. Audit final V12 replays (hard court): replay 1 first receiver speed .52 m/s at .133 s, .68 at .167 s, 1.23 at .233 s; following return struck at 6.42 m/s and projected 1.11 m of continuing movement over .2 s (speed 4.63 m/s). This is body momentum and bounded functional braking, not modeled foot slip: shoe traction is currently used only to bound extra split drive; ordinary hitter recovery calls advance without traction. A player cannot erase all COM momentum instantaneously at a sprint.

H22a: represent a foot plant as an effective short-duration impulse at a discrete event, only after motor onset, limited in direction and magnitude by available normal-force impulse, muscle peak, fatigue and speed cap. First offline 1 ms integration of existing V10-style split envelope (default 78 kg, no fatigue, landing .14 s) gives extra drive ∆v .741/.492/.254 m/s on hard/clay/grass; concentrate only this excess impulse (replace rather than double-count distributed drive), equal final speed to numerical precision. Hard reference speed .173 s increases .355→1.005 m/s under this idealized event approximation. Not empirical ground-reaction data; timing/force/position and reachable-set consistency must be verified in an integrated matched pilot.

H22b: traction-aware post-contact and pre-contact foot-plant braking. Illustrative .12 s stance, mean normal force 1.5 bodyweights (provisional), maximum horizontal speed change 1.50/1.20/1.02 m/s on hard/clay/grass from shared peak and friction limits. A 1.5 m/s incoming speed can be dissipated in one hard-court plant; 6.42 m/s cannot. Hard single plant then ordinary braking reduces 6.42 m/s stopping distance 2.17→1.95 m. Explicitly model distinct shoe-ground traction from ball restitution/friction and account for energy and finite stance, not instantaneous velocity zeroing. Test braking separately from launch impulse, avoid applying both impulse and continuous acceleration over the same stance.

H22c: deadline-aware choice of early settled vs moving contact. Example 2 m displacement, 1.2 s available, reference a=8, b=9.5 m/s², minimum time rest-to-rest .960 s, leaving .240 s to stabilize, whereas V12 timed moving approach reaches at deadline near 1.844 m/s. Existing settling intent is available but model almost never chooses it. Check matched conditional moving-versus-settled contact quality, execution covariance and physical preparation; include realistic plant and trunk constraints before concluding whether stronger motion-dependent impairment is warranted. No arbitrary reward or force to settle. Evidence from Giles & Reid (2021) previously cited supports speed-dependent stroke/braking mechanisms, not unlimited impulse.

Offline reproducible diagnostic `tools/probe_footplant.py`, numerical report `results/hypotheses/v13_footplant_pilot.json`. No new training or simulator changes; V10 remains running, V12 frozen.

#### E23 — independently tested footwork pilots (frozen V12, no training)

Protocol: isolated V13 worktree, fixed final V12 receiver and 329,600-point V10 tactical weights, only the learner's mechanics switched per point. Fixed original V10 receiver opponent, identical seeds, player profiles, states and random keys. 2,304 paired points per condition: 3 surfaces × 3 coverage priors × 2 batches of 128. The default control produced exactly identical batch aggregates across initial, refined and full-plant audits. No point reward, action policy or execution noise changes. Baseline wins 1363/2304 (59.16%), contacts 814/1603 (50.78%), 23 contacts below .75 m/s, 674 above 2 m/s, 717 launched replies.

- **H22a (split plant):** initial excess-only velocity impulse at motor readiness, capped by muscle/traction/speed, with same total integrated extra drive and no duplicate continuous boost, accidentally also disabled split-direction blend. 1305 wins (-58, -2.52 pp), 668 contacts. Retested keeping the original directional blend and disabling only the continuous extra force. Refined 1385 wins (+22, +.955 pp, 46 gained/24 lost; paired bootstrap 95% +.260 to +1.693 pp, unadjusted exact McNemar p=.0115), 813/1597 contacts (50.91%), 715 launched replies. Hard/clay/grass gains +5/+13/+4. In actual 72.2 mph replay (index 308), receiver maximum 1/360-s velocity change before .6 s .029→.478 m/s, both returned. Refined result promising but exploratory, retested after diagnostic and not a held-out seed replication. Original ablation reproduced by setting split fraction to zero in mode 1, rather than preserving directional blend.
- **H22b (braking):** mode 2 uses .12 s plant (mean 1.5 bodyweights provisional) cap and excess impulse, no duplicate cap; post-hit and settled pre-contact. 1360 wins (-3, -.130 pp, CI -.477 to +.217 pp), 813 contacts. Mode 4 separately compresses full post-hit plant impulse and suspends other propulsion/braking for the accounted .12 s. 1356 wins (-7, -.304 pp, 8 gains/15 losses, CI -.694 to +.087 pp), 812 contacts. Actual 14.4 mph running backhand (replay 308 second): first substep ∆v .025→1.255 m/s; continuation .2 s 1.105→1.006 m. Routine volley (378 first): initial .815 m/s stopped in first step; projected .2 s displacement .192→.016 m. Physical shape improves in these cases, no demonstrated tactical win gain. Pre-contact mode2 scarcely selected by frozen running policy; forced settled probes tracked separately. Stance duration and normal loading provisional, coarse event approximation rather than validated ground-reaction data.
- **H22c (early settling):** conservative estimated rest-to-rest reachability at same planned/noisy target with .16 s spare and turn/momentum allowance; switch running command to ordinary stop approach only when eligible. 1359 wins (-4, -.174 pp, CI -.521 to +.175 pp); 800/1589 contacts (50.35%), 105 low-speed contacts vs 23, moving contacts 594 vs 674; mean contact speed 3.48→3.22 m/s. Case 172 first shot: .665→.078 m/s, contact preserved, arrives appreciably earlier. No artificial stationary reward. Existing tactical kernel separate counterfactual (241 realized >2 m/s contact states, same geometry/action/noise, zero velocity only as diagnostic): failure probability .0702→.0583; launched 90.46→92.12% (5 gains/1 loss), paired-success mean launch 51.43→54.40 mph, sampled target error 1.56→1.40 m. The current kernel gives some advantage to settled strokes, but this is not a physical trajectory or causal match outcome.
- No racket overlimits in any full-point audit. Four new foot-plant tests plus eight timed arrival/first stride tests pass. Actual substep trace diagnostics compare recorded/unrecorded ball, positions, velocities, fatigue and step count; reject inconsistent samples. All four mode comparisons use the same points; confidence intervals are per-policy synthetic point variation and unadjusted for multiple pilots, not empirical athlete calibration.

Recommend replicating refined split impulse on new seeds and optionally combine with feasible early settling only after that; full braking event candidate improves visible post-contact behavior but requires measured kinetics and further validation, not automatic selection for a win-rate gain. Preserve V12 and running V10. Reports `results/hypotheses/v13_footplant_initial_audit.json`, `v13_split_impulse_refined_audit.json`, `v13_full_plant_audit.json`, `v13_footplant_motion_summary.json`, `v13_settle_execution_probe.json`. Reproduce with `tools/audit_footplant.py`, `tools/probe_footplant_motion.py`, and `tools/probe_settle_quality.py`.

### E24 — combined mechanics independent-seed validation, V14 joint PPO

Independent seeds 91301-series, same 2,304 paired points per condition across three surfaces and priors, frozen V12 receiver and 329,600-point tactical policy. Refined split-only replicates with 1353 vs 1341 wins (+12/+0.521 pp; paired CI -.174 to +1.172 pp). Combined mode 6 (split excess impulse retaining directional blend, full post-hit plant, surface-aware settled precontact plant, feasible early stop at same intercept) yields 1358 vs 1341 wins (+17/+0.738 pp; paired 54 gains/37 losses, CI -.087 to +1.519 pp, exact p=.093). Contacts 757/1575 vs 757/1569; contacts below .75 m/s 23→117, >2 m/s 592→560, launched replies 669→680, no racket overlimits. Explicitly prevent pre-contact plant from overlapping the compressed split step stance; retest same seeds reproduces all recorded aggregates. This supports non-inferiority within a synthetic-point pilot, not a proven superior or empirically calibrated mechanics model.

E25 preregistered joint training: wait for exact final V10 5,000,064-point checkpoint and audit (do not stop V10), verify mirror SHA-256, warm-start its tactical weights and final V12 1,000,064 receiver weights, new Adam states. Qualify mechanics on new seeds 92371-series using those final source weights; practical provisional pass criteria paired 95% lower win delta >= -2 pp, contact delta >= -3 pp, >=99% resolved, no racket-limit violations. Try combined mode6 first; only if it fails, test impulse+early settling (7), then impulse-only (1), otherwise native V12 mechanics (0). Record each decision and do not select by maximizing noise. Qualified modes remain fixed throughout joint training. Both policies act for their own player: tactical when hitting, receiver after realized outgoing launch. Separate contextual multinomial PPO actors/critics share terminal +/- point outcome, distinct masks/log-probs and optimizers. No shaped tactical/motion rewards. Four PPO epochs, LR .0008, entropy .012; 128 points/batch, 24-attempt horizon, staged groups of eight, 44 profiles, seed51, randomized environment/coverage; initial frozen V10/V12 pair, fixed receiver and scripted baselines, 45% historical paired snapshots after 20 batches. Train exactly 1,000,064 points, audit paired 1,536 held-out points vs unchanged initial joint policy in same qualified mechanics, stop. Do not extend to 5M until inspection. Report actual launch speeds, stroke mix, rally lengths, contact and settled/forward movement. Early settling remains a conservative physical feasibility-driven override, not a separately learned action; all existing tactical/interception intents are learnable.

Smoke test: 256 points using immutable intermediate V10 checkpoint 4,540,800 (NOT production source) and final V12, both actors changed max weights .00646/.00647, 8 Adam updates each, 262 tactical/232 controller decisions, zero racket overlimits. Paired immutable checkpoints, manifest and backup SHA verified. Joint credit mask unit test, existing controller policy and footplant tests passed. Production waits for final weights through `tools/run_joint_after_v10.py`; no intermediate warm-start. Queue writes durable phase, qualification and paired checkpoint manifests, verifies terminal target. Aggregate E24 reports `results/hypotheses/v14_combined_validation_initial.json` and `v14_combined_validation.json`.

E18 completion: V10 stopped at exactly 5,000,064 points. Native 1,536-point held-out audit 2,058 launches, 436 slices (21.19%), max 100.47 mph, 10 launches at least 85 mph and 7 unreturned at least 85 mph, zero racket-speed overlimits. Preserved final tactical checkpoint SHA-256 `6ec70a43d632e384d2faf18d54540262da74b3c179507f6ae216317020804d57`. Aggregate `results/hypotheses/v10_realism_5000064.json`, gate report `v10_gate_5000064.json`.

E25 qualification and launch verified: on 2,304 independent paired states across three surfaces/priors using exact final V10 and V12 initial weights, combined mode6 passed all preregistered gates: 1369 vs 1352 wins (+17/+0.738 pp, paired CI -.130 to +1.649 pp), 833/1638 vs 815/1627 contacts (+0.763 pp), low-speed contacts 107 vs 22, launched replies 739 vs 708, zero racket overlimits. No fallback tested. Queue launched V14 joint training with geometry14/mode6, original final V10 and V12 source hashes independently mirrored, target 1,000,064. At checkpoint 99,200 points (775 batches), tactical/controller actor max changes from initialization .494/.580, 3,100 Adam updates each, paired immutable hashes verified; no logged overlimits. Native joint training continues to fixed target then paired audit. Final qualification reports `results/hypotheses/v14_final_source_qualification.json`, `v14_qualification_decision.json`. Do not treat interim training statistics as independent evaluation.

E25 completed: V14 stopped at exactly 1,000,064 additional points (7,813 batches), both actors warm-started from exact final V10/V12, mode6 throughout. Final tactical/controller SHA-256 `d4bc656d77a891aad4ef5aac4b5135ab0c96fa6f3bd55e6dc1778e2e850a6513` / `bfe372bfd675d58489da83c23a5e3387d040347a76e5b18f7db91280c8a2c75d`, verified against immutable mirrored pair; actor max changes 1.654/1.726, both Adam counts 31,252, zero training racket overlimits. On the 1,536-point paired audit versus the frozen initial joint pair under identical mode6, wins 770→820 (50.13%→53.39%, +50/+3.255 pp, paired 132 gains/82 losses, bootstrap CI +1.367 to +5.078 pp, exact McNemar p=.000771). Contact per incoming launch 658/1302 (50.54%)→632/1232 (51.30%); settled contacts 73→75, moving 523→494, forward 244→250. Learner launch mean 51.71→52.26 mph, groundstroke 56.02→56.67 mph, slice share 13.09→12.68%, 85+ mph launches 14→13, unreturned 85+ 9→11, no racket overlimits. Mean launched shots per point 1.713→1.654, five+ launch points 71→46, three+ 330→325. Joint learning improves simulator point-winning performance but does not demonstrate longer rallies; investigate tactical decisions and defensive failures on actual replays before any further 5M training. Last 12,800 live training points (not an independent audit): 60.41% contacts, 54.43 mph learner launches, 58.21 mph groundstrokes, 12.68% slices, 409 five+ points, 98 learner 85+ launches (72 unreturned), 17.28% of contacts below .75 m/s. Aggregate `results/hypotheses/v14_joint_final_audit.json`. Do not start extension without inspection.

### E26 candidate — separate reachable contact volume from conditional stroke capability

User identified overly narrow fixed contact shells and realistic front-of-body compact/sweeping strokes. From source, default 1 m ball height ordinary shell centers are (.55,-1.106)/(+.993 lateral) m, widths .24/.15 m, no center band. 12-DOF dominant-arm offline diagnostic `tools/probe_body_contact.py`: direct .55 m forward center contacts at .65/1.0 m height are rejected by existing family unions but the existing provisional chain finds terminal racket pose/velocity witnesses (6.40 and 5.39 m/s compact head speeds, fixed forward face, .65 s window). It also finds a 19.70 m/s head-speed witness both at center and comfortable lateral contact. This reveals not only shell false exclusions relative to our model, but also that current unconstrained chain cannot substantiate a universal large body-shot power penalty. Existing chain only single dominant arm, no full-body self-collision, torque limits, closed-chain two-handed backhand or articulated ready-to-takeback transfer; successful witness is NOT established physically feasible human stroke. No ball trajectory evaluation in this diagnostic. Raw report `results/hypotheses/v14_body_contact_witnesses.json`. The curated V14 replays have terminal misses with shell gaps 1.18–2.66 m, so present examples do not show that modest broadening alone rescues most misses.

Proposed next experiment: build physically constrained stroke-family trajectory witness library using individual anthropometry, collision checking (including torso/limbs/racket), pose/rate/acceleration/torque and preparation constraints, two-hand closed-chain geometry, actual racket impact map. Separate contact reach from feasible outgoing velocity/spin/face set conditional on contact location, incoming ball, body velocity, prep and fatigue. Solve offline under multiple seeds, distinguish proven feasible witness from unresolved solver/infeasible, compress to conservative fast JAX representation and validate holdout trajectories and physical cap consistency. Same reach/shot map in planner, actual contact, action eligibility, shot execution and sampler. Estimate state-conditioned execution covariance via sensitivity to joint/timing/observation error; calibrate from real shots rather than inventing body-shot penalties. First run matched frozen V14 body-shot/contact and missed-flight diagnostics; preserve baseline, no changes to reward/training. No dynamics changes in E26 preliminary diagnostic.

### E27 — constrained body-contact witnesses (V15 frozen-policy pilot)

See [mechanics, equations and validation scope](v15-contact-witnesses.md).
Build 288 candidate single-arm contacts across eight exact synthetic bodies;
initial 50 accepted. Exact contact impact tests show reach alone is not useful:
zero legal returns from 8 m depth in 267 scenarios. Add 138 higher-speed/loft
candidates at already supported cells without weakening constraints. 96 pass
the initial sampled checks, 95 survive independent 241-sample/41-load checks;
40 cut and 55 sweep, 19 centered, all eight profiles represented. The
one rejected candidate is retained in diagnostics. Minimum sampled clearance
4.30 mm, maximum provisional generalized load ratio .998. Failed optimization
is not an anatomical impossibility result. Map is opt-in, preserves the old
shells, uses passive joint-dependent impulse and follow-through; no two-handed
backhand expansion or new training. The direct and matched audits test
utility rather than merely counting reachable contacts.

E27 results: in 1,215 stationary, prepared exact-center scenarios (not
population sampled), old shells reject all; 558 physically launched, 255 legal
first landings (35 centerline within .025 m); 91/405 at 2.5 m, 83/405 at 5 m,
81/405 at 8 m. At 8 m useful shots are only 21.56–31.46 mph; all 255 legal
launches independently reproduced and passed 241-sample/41-load actual
postimpact recheck. Ordinary 576 matched points under frozen V14 final
policies had identical 287 wins, 214/438 contacts, 871 launches, 10 five+
points, no racket overlimits, **no added witness activations**. E27 therefore
does not qualify for training: the map is demonstrably physically constrained
within its surrogate, but too sparse and too restricted in ready pose and
preparation to rescue observed ordinary misses. Follow-up must separate
geometric misses from compatible-ready/timing misses and actual impact
infeasibility, estimate their frequency on frozen held-out misses, and test
a continuous family of shorter emergency preparation trajectories (plus
closed-chain backhand), not arbitrarily make the patches larger.

Enriched 64-state frozen-policy integration check, selected from exact
legal direct contacts (not held-out incidence): control rejects all initial
states (invalid rather than losses); extension activates 64, launches 61
initial shots, 60 are met by the receiver, 64 resolved, 25 focal wins, 148
total launches, 2 five+ points, zero cap violations. This confirms actual
game integration, not a win-rate improvement. Preserve V14, V15 not
promoted; no weights trained or overwritten. Summary
`results/hypotheses/v15_contact_pilot.json`; reproducible accepted library
`results/hypotheses/v15_contact_library.json`; raw diagnostics preserved.

### E28 — preparation duration derived from constrained joint path (V16)

User correctly identified the .58 s V15 universal time as a placeholder.
Timing-only intervention holds each of 95 terminal poses, velocities,
faces, contact locations and compatible eye-level ready pose fixed.
Search direct quintic or shortened staged trajectories on a .02 s grid,
check rate, acceleration, load, collision and head/segment limits,
independently recheck 481/81 samples and fatigue-retimed torque envelope.
84 shorter feasible upper-bound witnesses, fastest cut/sweep .22/.26 s,
medians .47/.48 s, 11 unchanged. 252/255 targeted previously legal
contacts have faster matches; at intermediate sub-.58 s windows V15
rejects all, V16 actually launches all 252 legally with independent
dense post-impact verification. These are enriched prepared states.
Remove additional old stroke-table timing penalty on the witnessed
execution path via an explicit derived-difficulty switch; retain legacy
heuristics for ordinary shells not covered by joint paths.

Independent 1,152 matched ordinary points (frozen final V14 both sides,
3 surfaces ×3 priors) equal in every measured aggregate: 568 wins,
385/873 contacts, 1,723 launches, no cap violations or mapped attempts.
Actual recorded 576-state first-flight audit: 518 launched, 243 contacted,
230 legal unreturned. Zero of those misses intersected the mapped patches
on realized stances; minimum gap .642 m, median 2.908 m. In actual
forecast, however, 156/518 have mapped feasible movement/height stance;
V15 123 time-feasible, V16 147, no feasible mapped selection in either.
Hence timing is genuinely improved, but non-activation is not evidence
that no alternative stance exists. Test planner ranking versus actual
execution in E30. No retraining or promotion.

### E29 — one canonical joint ready pose, lateral capability pilot

136 new compact/fast candidates from a single eye-level joint configuration
per eight profiles, rather than choosing a separate ready pose for each
shot. Search joint timing without legacy compact-time gate, 80 third-checked
paths: 55/72 blocks, 22/48 sweeps, 3/16 fast sweeps. Median block/sweep
duration .54/.63 s, min .18/.36; all within surrogate constraints.
1,215 exact-center physical impact scenarios, 144 legal (108/405 at
2.5 m, 23/405 at 8 m, 13/405 at 10.5 m); 56 overlap original shell union,
no fast-sweep legal trajectory, max 30.98 mph. Cannot replace old
comfortable groundstroke model yet. E29 separate offline library. No
evidence that ordinary full-speed strokes should be restricted to this
incomplete set. See [V16 derivation and audits](v16-joint-preparation.md).

E28 additional invariance test: on eight identical prepared central
contacts, changing every old preparation-table entry .01→1.50 s
leaves all joint-mode outputs (launch, timing, difficulty, failure,
miss, workload/recovery) unchanged <1e-6 with the new switch enabled;
old penalty control changes failure probabilities. This explicitly
removes the surrogate stroke clock from the witnessed execution path,
while leaving ordinary unmodeled shells unchanged.

### E30 — forced mapped stance selection (diagnostic only)

On 525 independently seeded actual first launches, 121 have a feasible
mapped forecast. Prefer this mapped stance in treatment without any
relaxed constraint or changed reward; matched frozen policies/keys.
Selected 0→121, all contacts 230→201 (3 gains/32 losses), mapped
contacts 1→82, all reply launches 193→153, mapped launches 1→54,
legal replies 155→81 (4 gains/78 losses), mapped legal replies 0→2,
zero racket overlimits. Forced preference fails; not a training
candidate. The near-empty legal result after real contact isolates
another failure mechanism distinct from reaching and preparation.

### E31 — all-template legal reply enumeration at realized contacts

Repeat E30 with immutable state capture; aggregate outcomes exactly
reproduced. At all 82 actual mapped-only contacts under priority, enumerate
every eligible ready joint template with actual ball, player motion,
fatigue, time and passive impact; enforce denser postimpact loads/geometry,
no shot-choice penalty or stochastic miss. 59/82 have a physical
reply, only 2/82 have any legal first landing (frozen actual also 2).
Thus the finite template set, not tactical learning alone, is limiting
usable shot capability. This is not an upper bound on a real human's
ability. No training.

### E32 proposed — incoming-ball-conditioned inverse joint impact

Generate useful candidate outgoing trajectories conditioned on the
actual incoming state, then solve coupled q, qdot, racket-face orientation,
prep path and impact impulse subject to physical constraints; test legal
net clearance/first landing on independent held-out states with full
postimpact checks. Compare to E31 finite library and report capability
coverage separately from tactical choice. No shaped reward, no arbitrary
pace increase, no forced mapped preference. Expand ordinary stroke
coverage and eventually two-arm closure and full body; do not discard
legacy shell kernel until validated replacements exist. The hypothesis
is that conditional joint impact rather than unconditional generic
velocity templates yields substantially more reachable legal replies.

### E32 — incoming-ball-conditioned inverse joint impact (V17)

Hold original single-arm physics, body/patch limits, fatigue, friction,
restitution, and point reward fixed. Invert the sticking candidate
impulse for desired legal outgoing velocity, solve bounded joint rates
and optional face IK at contact, search direct/staged/fixed-waypoint
prep trajectory, and re-evaluate actual passive collision/spin, actual
postimpact recoil, and legal first flight. Development 20 E31 states:
6→11→14 solved with improved path search; freeze solver hash/parameters
before independent 100301-series evaluation. 103 actual mapped-only
contacts from 576 first states, V16 exhaustive fixed templates 2/103
legal. Inverse initial 67/103; independent 481/81 strict 55/103
(53.4%, passes prior 50% capability gate). Of 12 rejects: 11 preparation
window rounding excesses .29–4.73 microseconds; 1 dense load failure.
Deterministically clamp only those 11 durations and repeat the full
third check without new optimization: 66/103 (64.1%, exact 95% CI
54.0–73.3%), 64 paired gains/0 losses vs V16, one load candidate
still rejected. Accepted 66 no observed constraint violations.
Speed 18.95–37.26 mph median 27.75, spin magnitude 297–3757 RPM
median 1390, prep median 1.259 s (not optimized for time).
Conditional capability hypothesis supported in this surrogate, not
an unbiased defense rate or proof of human feasibility.

Offline search median 4.65 s/state, not suitable for training. Compiled
JAX analytic load/path check agrees with all 67 dense third-check
path results (corrected durations), warm median 12.54 ms; bounded rate
kernel .464 ms with all 67 geometric velocity residuals <=.06 m/s.
End-to-end online solver not yet integrated. See
[V17 derivation and qualification](v17-inverse-impact.md).

### E33 — conservative compression of inverse development motions

On full E31 development data 62/82 initially solved, 58/62 converted to
nominal, no-impact follow-through and fatigue-checked reusable
templates. Append to V16 only; never use E32 held-out certificates.
Fresh 101301-series 115 mapped contacts, static V16 2 legal options
vs compressed 17 (14.8%, 15 gains/0 losses), 79→87 physical options.
Forced priority actual 528 matched launches: mapped legal replies
1→9, all legal replies 78→83, still far inferior to normal ranking 180.
Normal 576 paired points on independent 102301-series: identical
299 wins, 225/460 contacts, 928 launches, zero mapped attempts,
zero cap violations, no paired winner changes. Deployable compression
fails conditional 50% and ordinary improvement gate. No 200k training
started; no prior weights modified. E32 supports inverse optimization,
not the finite approximation.

### E34 proposed — compiled continuous conditional search and movement

Use the validated JAX rate and path kernels for bounded vectorized
candidate search against actual incoming ball and preparation windows.
Precompute development-only face/geometry variants, solve actual
terminal rate and verify whole path/impact on device; measure end-to-end
compute and coverage on untouched states. Avoid blanket mapped
priority or legalizing outcomes by injecting target velocity. Only
promote if ordinary legal defense improves with zero checked
violations, then run user-approved fixed 200k joint policy pilot.

#### V17 replay observation — apparent second elbow

The FK chain has one elbow flexion coordinate and a wrist with forearm pronation, flexion and deviation; racket shaft attaches directly at the wrist. The earlier pelvis-to-shoulder diagonal looked like an extra arm segment. Visualization now labels the anatomical joints, distinguishes forearm from racket, draws a torso reference, and displays elbow flexion and forearm-to-racket angle. No physics or trajectory changes. Three certified replay cases (81, 2, 64) have contact elbow flexion 64.2°, 67.0°, 74.6° and forearm-to-racket angles 17.5°, 6.7°, 18.1°; peak forearm-to-racket angles through their saved paths 80.6°, 80.8°, 67.9°. The latter are not independently measured wrist angles (racket orientation also includes wrist deviation); they flag a biomechanical validation question. Existing independent wrist flexion/deviation bounds and direct wrist-to-racket attachment are provisional. Test a measured coupled wrist range and anatomically accurate hand/grip representation before treating an extreme bend as human-valid. Do not alter limits just to improve the animation.

### E35 / E36 — V18 functional shot capability pivot

User chose functional reach/shot outcomes rather than anatomically
unvalidated torque trajectories. Keep ball flight/bounce, fatigue,
movement, score and point reward. Continuous stroke-specific regions
on both sides in front of the body; central compact contacts, reduced
quality near body and at uncomfortable heights; speed/spin capability,
preparation, recoil/abstract recovery, Gaussian execution uncertainty
conditional on player and state. Reduced-order passive effective
racket impact shares one linear/angular impulse, with energy, Coulomb,
restitution and head-speed bounds. No joint pose claimed or legal
landing oracle. Mode1 kernel alone, mode2 broader inward region.
104301-series 576 focal matched frozen V14 points: control/narrow/
expanded wins 293/288/299, contacts 177/179/195, launches 853/892/903,
five+ 5/10/12, expanded 174 new contacts and 157 launches,
no cap violations. Symmetric 105301-series 576 matched points:
contacts 204/265/282, launches 910/1035/1075, five+ 11/28/34,
251 newly admitted attempts/233 launches. Fixed intent lattice on
actual prior V17 captures mode2 71/103 and 82/115 verified legal
options, all audited launches physically consistent. 28/103 geometry
misses often .70–.85m ahead; test coupled forward reach separately.

### E37 — coupled forward/lateral contact volume

Mode3 extends forward reach to .92m (height scaled) while constraining
the actual combined forward/lateral distance by the old height-
dependent outer radius; prevents rectangular corner overreach.
115 captured contacts 95 legal (82.6%), no geometry exclusions,
zero audited violations. Independent 106301-series 576 focal match:
control/narrow/mode3 wins 310/310/289, contacts 206/227/243, launches
897/951/978, five+ 11/25/26, 211 newly admitted attempts/190 launches.
No cap violations. Frozen V14 win deficit despite contact coverage.

### E38 — functional precision, dynamic balance and overhead comfort

Mode4 explicitly scales uncertainty by reduced positional quality;
motion reduces power (max 18% drive/10% compact by balance), overhead
comfort over shoulder. Controlled fresh comfortable FH 78.8mph,
2740RPM vs high-spin intent 71.8mph/3759RPM; jammed FH 37.2mph,
running FH at 5.5m/s 68.9mph, fatigued FH 55.5mph. Lateral landing
SD in 256 noisy executions .147m comfortable, .241m jammed,
.199m moving, .301m fatigued. Center slice 33.1mph, net volley
31.8mph, overhead 71.1mph. Preparation times are functional synthetic
priors, not measured humans (center volley placement .064s after
separately modeled reaction, needs calibration). 93/115 captured
contacts have legal options, 39,439 actual impulses independently
checked zero violations. Same 106301 ordinary points: wins 269 vs
310, contacts 248/477 vs 206/430, launches 976 vs 897, five+ 21 vs 11,
218 new attempts/190 launches, no cap violations. Quality behaves
more plausibly but frozen-policy win gate fails.

### E39 — comfort-aware interception ablation

Fixed mode5 score caps unused reach slack .60m and adds 1.0*(Q-1)
among physical feasible candidates; same mode4 functional model and
reward. Fresh 109301-series 576 matched points legacy/mode4/mode5:
wins 291/245/246, contacts 192/225/229, launches 872/937/955, five+
8/22/22, focal mean mph 50.61/42.71/42.60; new attempts 207/204 and
launches 182/181; no cap violations. The fixed comfort ranking does
not recover the frozen-policy loss. Hypothesis not supported.
Predeclared cross-physics qualification fails, do not launch 200k
production pilot. V18 remains opt-in, no earlier weights changed.
Next distinct scientific experiment: adaptation of tactics and
movement under identical V18 mechanics (same-physics matched
frozen-vs-trained comparison), not tuning reward or forcibly
preferring central contacts. Real player calibration remains
essential. See [V18 model and audits](v18-functional-capabilities.md).
