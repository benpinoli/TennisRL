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
