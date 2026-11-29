# E10b — active-point compaction (numerical backend only)

V7 remains the multinomial actor-critic: raw observation 111, named feature vector 171, 34 action logits, actor weight matrix 171×34 and conditional action matrix 34×34; no hidden layers. The main cost is the event-driven physical simulation rather than the actor or optimizer. V4 recent throughput ~42.5 points/s, v5 ~24.8, v6 pilot ~14.7, v7 prior to optimization ~12.9. Longer rallies and receiver flexibility checks (8 possible stances ×8 stroke/side candidates) contribute. Full-width vectorization of independent, variable-length JAX while loops incurs work until the slowest point finishes; scalar conditionals inside vmap do not necessarily skip expensive branches for individual lanes.

## Intervention

Sort active points before terminal ones, split into groups of eight, use the exact existing step kernel on each active group, skip groups that are wholly finished, restore the original indices. Per-point keys, states, actions, profiles, timings, event integration, rule constraints, noise, policy, reward and PPO hyperparameters are unchanged. Different XLA vector widths can alter float32 rounding; mathematically the same algorithm, **not bitwise identical**. Training only selects `--simulation-chunk 8`; held-out evaluation remains on the original full-width backend for comparability.

## Evidence

First fixed 128-point batch benchmark (two timed repeats after each compile): original 11.65 p/s, chunk32 30.92 p/s, chunk16 46.74 p/s, chunk8 62.61 p/s. Some eventual trajectories disagreed; do not claim exact equality.

Independent validation on 768 paired points, six seeds, frozen 211,200 checkpoint. Predeclared acceptance gates: identical first choices, zero racket-speed budget violations, final winner disagreement <=2%, absolute mean attempt difference <=0.06, launch fraction difference <=2 percentage points. All passed: original median 11.98 p/s vs grouped 52.95 (4.42×); 10 eventual winners differed (1.30%), first shot choices/launch/contact flags all matched, peak first-shot speed difference 0.000027 m/s, mean attempt delta +0.0195, launch fraction delta +0.095 pp, zero violations for both. This is finite-sample evidence, not proof that every future trajectory is identical or distributional equality. Small roundoff can change contact or branching decisions, so continued training is a documented numerical-backend fork, not a bit-for-bit continuation.

Results: `results/hypotheses/v7_backend_benchmark.json`, `v7_backend_validation.json`. The original 1M/5M gate is unchanged; use the prior checkpoint's optimizer, actor/critic, historical bank, RNG and count. No restart from random weights. Capture the precise transition checkpoint in the run ledger.
