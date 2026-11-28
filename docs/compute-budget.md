# Compute and time budget

Planning estimates, not measured TennisRL throughput. Use BYU Research Computing if faculty-sponsored access and allocation are available. Start on CPUs and one GPU; scaling before validation adds expense without improving science.

## What counts as a shot?

A shot is one attempted stroke decision (including serves, faults and missed contacts when represented in the environment). Physics integration steps, observations, learner transitions and both-player decisions are separate counters. For example, at a 120 Hz physics step and approximately one second per shot, one billion shots imply roughly 120 billion physics steps before other overhead. Actual flight duration varies.

Apple's [ICML paper](https://proceedings.mlr.press/v267/cusumano-towner25a.html) reports 1.6 billion km simulated and roughly 42 years of driving experience per hour on a single eight-GPU node. This is evidence for a batched simulation architecture, not a reliable conversion to tennis shots. The [2023 physically simulated tennis paper](https://cs.stanford.edu/~haotianz/vid2player3d/data/tennis_skills_main.pdf) reports about a billion low-level training samples in 12 hours on one A100, plus five billion high-level samples in around two days. Those samples are not necessarily completed shots either.

## Throughput sensitivity

Define r as single-GPU end-to-end shots per second including policy inference and scheduled learner updates, G as GPU count, and e as scaling efficiency. For N shots:

- Active wall hours = N / (3600 × r × G × e).
- Allocated GPU-hours = G × active wall hours.
- Calendar time includes scheduling, preemption, debugging and experiment analysis.

For one billion shots, before extra evaluation and reruns:

| Single-GPU shots/s (assumed) | One GPU | Four GPUs at 80% efficiency | Eight GPUs at 70% efficiency |
|---:|---:|---:|---:|
| 100 (downside) | 115.7 days | 36.2 days | 20.7 days |
| 500 | 23.1 days | 7.2 days | 4.1 days |
| 1,000 | 11.6 days | 3.6 days | 2.1 days |
| 2,000 (planning midpoint) | 5.8 days | 1.8 days | 1.0 day |
| 5,000 | 2.3 days | 17.4 hours | 9.9 hours |
| 10,000 (stretch) | 27.8 hours | 8.7 hours | 5.0 hours |

Engineering target: 1,000–5,000 effective shots/s/GPU for the simplified environment. At that rate one billion shots costs 56–278 GPU-hours on one GPU or 69–347 GPU-hours on four GPUs at 80% efficiency. If the environment runs at 100 shots/s/GPU, it costs 2,778 GPU-hours on one GPU instead. These rates are assumptions, not a promise. Measure the complete loop early.

## Recommended allocation

| Milestone | Calendar from kickoff | GPU-hour planning allocation | Hardware |
|---|---|---:|---|
| Reference simulator and benchmarks | 4 weeks | 20–100 | CPU workstation + one GPU |
| First learned policy and repeatable pilot | 6–8 weeks | 100–500 | 1–2 GPUs |
| Reproducible population self-play study | 3–4 months | 2,000–10,000 | 1–8 GPUs, mostly parallel independent trials |
| Tracking, inference and real-player predictive study | 6–12+ months | 5,000–30,000 additional | 1–8 GPUs with video preprocessing |
| Advanced humanoid control and extensive real-world calibration | Year 2+ | 20,000–100,000+ additional, placeholder | Benchmark independently |

The early allocation bands are scope-dependent envelopes, not mandatory spending or existing allocations; later ranges are especially speculative. A focused first paper can be substantially cheaper with smaller budgets. Research calendar includes coding, calibration, experiment design and analysis rather than uninterrupted GPU work.

### Example population study

- One billion shots per run × 20 runs = 20 billion shots (e.g., 4 configurations × 5 seeds, including a simple baseline).
- At 2,000 shots/s/GPU, single-GPU independent trials cost 2,778 active GPU-hours in total. A 1.5× planning multiplier for evaluation, retries and compilation yields about 4,167 GPU-hours.
- With eight GPUs concurrently executing independent trials, that corresponds to about 22 days of continuously available capacity, not including scheduler queues.
- For 20 billion shots at the 1,000–5,000 target, the same multiplier gives 1,667–8,333 GPU-hours.

Independent seeds generally provide better parallel efficiency than splitting small policies across GPUs. Learn from 1–10M and 100M shot runs before funding billion-shot experiments. Stop at convergence or a failing validation gate, not an arbitrary shot count.

## BYU and cost

[BYU's resource inventory](https://rc.byu.edu/documentation/resources) lists accelerator nodes including H200, L40S and preemptible A100/H100 capacity. Actual availability, eligible allocations and costs depend on access and scheduling. Use Slurm, CPU jobs for preprocessing, one GPU per independent seed, checkpoint/restart for preemption, and resume log/checkpoint metadata. Reserve multi-GPU jobs for demonstrated benefits. Request an initial 500 GPU-hour allocation (or equivalent approved capacity), then request around 5,000 GPU-hours once the pilot is validated.

For external rental budgeting only, a hypothetical rate of $1–$4 per GPU-hour implies $500–$2,000 for 500 GPU-hours or $5,000–$20,000 for 5,000 GPU-hours. These are arithmetic scenarios, not current provider prices or BYU charges. No rental or hardware purchase is necessary to begin if suitable university allocations are available.

## Video processing and storage

Do not keep every training transition: 1 billion shots at even 512 bytes each is 512 GB. Retain aggregate metrics, bounded rollout buffers, selected trajectory samples, configurations and periodic checkpoints. Plan 100–500 GB for early experiments. If needed, estimate real footage separately: 50 two-hour matches at 30 FPS contain 10.8 million frames; a measured end-to-end pipeline at 100–500 frames/s/GPU would take 6–30 active GPU-hours per pass. Fifteen thousand such matches would contain 3.24 billion frames and require 1,800–9,000 GPU-hours per pass at that illustrative rate. Multiple detectors, retries, calibration, training and human annotation can greatly increase this budget. At a hypothetical 5 Mbps compressed video bitrate, 50 matches need ~225 GB and 15,000 matches ~67.5 TB, excluding derived products. Rights and quality are more important than acquiring footage at that scale.

## Immediate go/no-go

1. Build and validate CPU reference physics.
2. Measure one-device JAX throughput and memory at several batch sizes.
3. Measure end-to-end learning speed and cross-play gains at 1M–100M shots.
4. Update throughput estimates from measurements using the calculator; expand to historical opponents and population training only if progress is real.

The binding constraint is likely research engineering and calibration, not raw accelerator capacity. Expect approximately 1–2 months to establish a pilot, 3–4 months for a convincing synthetic self-play study, and 9–12+ months for serious personalized predictive results if funding, data and collaboration are secured. Real-world prescriptive validation is a separate prospective experiment and may require longer.

## First measured local pilots (November 28, 2026)

Four CPU-only experiments generated a combined 515,598 attempted shots across 277,760 independently initialized points. Full rally simulation includes both players, inverse aim, stochastic execution, observation, policy inference and PPO updates. The separate ball-only microbenchmark reached approximately 3,335 physics shots/s at batch 1,024. These are **not GPU measurements** and the training configurations differ, including randomized physics and broader starting states. See [training summary](../results/training_summary.json) for measured per-run durations and blocks. BYU GPU throughput remains the next compute benchmark; the original billion-shot budget stays a conditional planning scenario.
