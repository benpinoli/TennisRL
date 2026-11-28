# First research sprint: from physics to competitive points

**Goal:** produce a reproducible reference environment and benchmark whether physically plausible tennis points can be simulated at accelerator scale. Establish the conditions for the emergent-strategy experiment, not a professional digital twin.

| Week | Deliverable | Acceptance criteria |
|---|---|---|
| 1 | Ball/court reference implementation | SI coordinate convention, analytic vacuum tests, drag/spin sign tests, timestep convergence, bounce/net/line events |
| 2 | Player and shot model | Acceleration and speed limits, feasible contact windows, deterministic seeded execution, observed error variance matches configured synthetic distributions |
| 3 | Point environment and scripted policies | Direct contact-state initialization, rally/terminal transitions, reward antisymmetry, role symmetry, replayable seeds, at least ten sampled capability profiles and simple baselines |
| 4 | Batched JAX environment | Numerical parity with reference on fixture trajectories; JIT/vmap benchmark, memory/occupancy data at multiple batch sizes, baseline cross-play matrix, short learning smoke test |

There is no serving dependency: initialize arbitrary feasible contact states, with independent fatigue and pressure context. Larger action libraries, empirical calibration, and extensive league training can extend into later sprints.

## Planned package boundaries

- `physics/`: trajectory integration, court, collisions.
- `players/`: capability distributions, reachability, execution kernels.
- `env/`: state/action/observation interfaces and scoring.
- `policies/`: scripted and learned policy interfaces.
- `training/`: batched rollout, learning, checkpoint populations.
- `evaluation/`: cross-play, validity tests and reproducible benchmarks.
- `calibration/`: later evidence ingestion and inference.

## Initial benchmark

Count every attempted stroke (including serves, faults and missed contacts when modeled) exactly once; separately count completed points, control decisions and physics substeps. Use the same shot definition for budgets and profiling. Record resets, device, dtype, integrator resolution, batch size, compile time, memory, policy/update throughput and evaluation overhead. Warm up before timed runs; block on device completion before stopping the timer. Test batch sizes 256, 1024, 4096 and larger only when memory permits. Compare CPU reference and GPU physics fidelity, and measure the speed/accuracy tradeoff.

Start on one GPU. Only scale when the learning curve and physics tests justify it. Target an initial end-to-end throughput of 1,000–5,000 shots/s/GPU as an engineering target, not an established result; include a 100 shots/s downside case in allocation planning.

## Decision gates

- No billion-shot run before measured end-to-end throughput and reference parity.
- No claim that a learned strategy emerges reproducibly without several independent seeds and comparisons to scripted policies.
- No generalization claim without cross-play versus independent policies and held-out capabilities.
- No personalized conclusions without calibrated real-world evidence.
