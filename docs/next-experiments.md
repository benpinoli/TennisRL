# Next experiments and training scale

An update (training batch) is B independently initialized point episodes, not B individual ball shots. PPO then performs four optimizer epochs by default using the learner's valid decisions. The completed pilots used 192–256 points/update. Across 277,760 episodes we observed 515,598 attempted shots (1.856/point); stronger, more consistent players may produce longer rallies.

| Goal | Updates per seed | Points/update | Points per seed | Approximate shots at current 1.86/point |
|---|---:|---:|---:|---:|
| Basic learning pilot | 150–500 | 192–256 | 29k–128k | 54k–238k |
| First serious GPU league | 1,000–3,000 | 1,024 | 1.02–3.07M | 1.9–5.7M |
| Larger population study | 5,000–20,000 | 1,024–4,096 | 5.12–81.92M | 9.5–152M |

The first band is informed by the local pilots; the later bands are provisional experimental budgets, not guaranteed convergence estimates. Measure actual rally lengths and end-to-end throughput. Use at least three independent seeds per configuration; compare equal shot budgets, not just equal numbers of updates. Do not extrapolate CPU-only measurements to BYU GPUs.

## What counts as good?

1. Beat several independently specified scripted opponents on matched held-out snapshots, with confidence intervals and negligible unresolved outcomes.
2. Retain the gains across independently perturbed surfaces/ball coefficients, fatigue states, player types, receiver controllers and held-out starting states.
3. Demonstrate physically plausible trajectories and shot distributions, diverse tactical behavior, and realistic rally lengths compared with authorized measurements.
4. Show real-world predictive validity and ultimately prospective improvements from an intervention before calling the policies good tennis coaching.

## Priority

- **Now:** visually inspect replayed matchups and diagnose poor movement, execution, shot selection and policy collapse. Improve the receiving movement controller; it is still scripted, not learned.
- **Next:** run identical benchmarks on a BYU GPU. Use 1,024-point updates initially, measuring optimizer/rollout wall time, memory and shot counts; expand batch size only if beneficial.
- **In parallel:** obtain consented calibrated tracking (especially bounce speed/spin, intended shot targets and player movement). Fit physical and execution parameters; include measurement uncertainty.
- **Then:** run 1,000–3,000 updates per seed for a population, checkpoints and cross-play every 100–250 updates. Explore stronger or autoregressive action policies and learned movement. Expand budget only when held-out cross-play and realism improve.
- **Later:** move to more extensive PSRO population and real-player posteriors, then millions/billions of verified rollouts.

## Watch a point

```sh
python -m tools.replay --demo --out runs/replay.html
python -m tools.replay --snapshot examples/contact_snapshot.json \
  --player-a artifacts/seed23_coverage_final.npz \
  --player-b safe --out runs/custom_replay.html
```

Open the generated HTML file in any modern browser. No server or network needed. The viewer uses actual recorded JAX simulator substeps; there is no separate animation physics engine. It displays top-down and elevation views, ball speed, full spin vector, fatigue, intended landing and recovery targets, and a shot-by-shot timeline. Demo mode includes a selected longer learned-policy rally, a matched fatigue experiment and a longer scripted control. Curated replay selections are labelled and should not be used as unbiased performance estimates.
