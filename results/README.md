# Synthetic research results — November 28, 2026

Four completed CPU-only experiments, **277,760 independent point-start states and 515,598 attempted shots**. No serving model, no prior-match simulation, no human demonstrations, and no reward for specific tactics. The complete physical parameters and four-dimensional fatigue state condition every point.

| Run | Updates | Points | Attempted shots | Training condition |
|---|---:|---:|---:|---|
| seed7 | 500 | 128,000 | 220,122 | Fixed hard court; scripted then historical opponents; legacy intercept |
| seed19 | 320 | 61,440 | 127,421 | Margin intercept, randomized world, historical opponents |
| seed23 | 300 | 57,600 | 109,837 | Broader contact states, fatigue sensitivity, randomized physics |
| seed31 | 160 | 30,720 | 58,218 | Frozen response to seed7 final under margin/coverage/domain randomization |

[Training summary/configurations](training_summary.json) · [Inference policy weights](../artifacts/README.md)

![Learning curves](figures/learning.svg)

Training win rates cannot be compared directly: configurations, opponent schedule and state prior vary. The test tournaments below are the appropriate comparisons.

## Held-out policy results

The initial seed7 final policy beat the initial random network 71.5% and the scripted baselines 56.1–65.8% in the legacy environment. Its advantage attenuated against the improved intercept controller—important evidence of simulator dependence.

| Policy | Safe | Deep | Angle | Adaptive |
|---|---:|---:|---:|---:|
| Seed7 final, original controller (512 points/pair) | 65.8% | 56.1% | 57.0% | 59.0% |
| Seed7 final, margin transfer (512 points/pair) | 62.7% | 48.6% | 50.2% | 51.4% |
| Seed19 final, margin (independent 512 points/pair) | 64.1% | 50.0% | 57.0% | 58.4% |
| Seed7 final, broader states (384 points/pair) | 52.1% | 51.6% | 56.0% | 56.2% |
| Seed19 final, broader states | 53.4% | 51.3% | 57.0% | 59.1% |
| Seed23 final, broader states | 54.7% | 53.9% | 54.7% | 57.0% |
| Seed31 frozen response, broader states | 52.1% | 52.1% | 56.8% | 58.3% |

The four trained policies are near parity with each other under the broader held-out contact prior. The frozen response did **not** conclusively beat the target: 47.9% versus seed7 on broader held-out states. It is a response-oracle pilot, not proof of an optimal best response. The clay/high-fatigue stress test similarly shows remaining weaknesses. Confidence intervals and unresolved outcomes are in the machine-readable reports.

![Cross-play on margin controller](figures/crossplay.svg)

- [Legacy tournament](tournament_earliest_seed7.json) and [restricted meta-game](meta_earliest_seed7.json)
- [Legacy transfer to improved controller](tournament_margin_transfer_seed7.json)
- [Robust tournament](tournament_robust_seed19.json) and [restricted meta-game](meta_robust_seed19.json)
- [Clay/high-fatigue broader-state stress](tournament_clay_stress.json)
- [Final broader-state tournament](tournament_final_coverage.json), both role assignments, 192 base snapshots per pair

## Fatigue as a causal state dimension

In one specified synthetic contact state, changing only hitter fatigue (128 matched replicas per intervention) changed the best of the tested actions. Deep-away was 95.3% in the fresh scenario versus 60.2% when all four fatigue values were high. The safe center shot changed from 92.8% to 72.2%, becoming the best tested action when fatigued. Individual fatigue components had different effects.

![Fatigue sensitivity](figures/fatigue.svg)

[Source snapshot, paired results and intervals](fatigue_sweep_hitter.json). This is a controlled simulator counterfactual, not calibrated probabilities for any real athlete.

## Physics and numerical audit

![Spin and bounce physics](figures/physics.svg)

- Published oblique bounce cases show substantial translational slowing and generated spin. A bounded effective-parameter fit reproduced both published examples, but fitting two impacts is not independent empirical validation. [Calibration details](calibration_examples_v2.json)
- [Sparse trajectory inversion](sparse_arc_demo.json) reports spin identifiability limitations when timestamps and spin are missing.
- [Timestep sensitivity](simulator_sensitivity.json): at 128 held-out points, 120 Hz vs 240 Hz agreed on 96.9% of winners and both gave side 0 win fraction 45.3%. Individual trajectories can differ due to discrete contacts.
- [Critic calibration](value_robust_seed19.json): 512 simulated outcomes from 128 independent snapshots, Brier 0.189 vs 0.250 for constant 50%; log loss 0.557. The critic was evaluated with the learner as initial hitter against a specified scripted opponent mixture, not actual players.

## Interpretation

These pilots establish that the simulator, stochastic action model, train/evaluate loop and counterfactual state-space analysis run end to end. They do not prove that a policy discovered a general human-optimal tactic. Policy entropy can collapse, receiver modeling and surface assumptions affect learned strategy, and current player profiles are synthetic. Next: GPU throughput, matched independent seeds, more capable within-flight movement policies, licensed or measured physical/player data, hierarchical posterior inference, and independent prospective validation.

- [Revised spin/contact multinomial pilot](pro-spin-multinomial.md) (80 updates, held-out results and coefficient edit).

- [Completed million-point geometry-v3 control](million-control.md) — final held-out tactics, cross-play and shot-speed/rally diagnostics.
