# TennisRL

**Player-specific stochastic simulation, competitive self-play, and optimal tactical and biomechanical control.**

TennisRL is a proposed research platform for learning tennis strategies in a physically grounded, probabilistic world model. The ultimate goal is to estimate individual players' capabilities from evidence, discover robust and opponent-specific tactics through large-scale competitive simulation, and test whether those tactics improve real play.

## Central research question

Can large-scale competitive self-play, constrained by empirically estimated human capabilities, discover player-specific tennis strategies that outperform existing tactical policies in real-world play?

The simulator must distinguish what players normally choose to do, what they can physically do, and how reliably they can execute an intended action. Prediction alone does not establish counterfactual or prescriptive validity.

## Initial experiment

Test whether realistic strategies emerge from competition without rewarding specific tactical patterns.

- Three-dimensional ball flight with drag, spin, wind, bounce and net events; [professional RPM anchors](docs/spin-calibration.md).
- Initialize directly from a feasible rally contact or airborne state; no serving or preceding match history required.
- Acceleration-limited two-dimensional player locomotion and time-dependent reachability.
- Conditional stochastic stroke execution; intended action differs from realized action.
- At least ten synthetic player archetypes sampled from continuous capability distributions.
- Scripted opponents, batched RL, historical-checkpoint self-play, and cross-play tournaments.
- Point wins as the initial reward; eventual match wins as the full-game objective.

Track emergence of court geometry, recovery, pace variation and exploiting stroke asymmetry as evaluation outcomes, not reward terms.

## Architecture

```mermaid
flowchart TD
    A[Authorized match footage and tracking] --> B[State estimation]
    B --> C[Player capability posterior]
    E[Synthetic player population] --> D[Stochastic physics simulator]
    C --> D
    D <--> F[Competitive RL population]
    F --> G[Robust and opponent-specific policy]
    C --> H[Future biomechanical optimization]
    G --> I[Coaching hypotheses and validation]
    H --> I
```

## Research plan

- [Technical design and research proposal](docs/research-plan.md)
- [Compute, timeline and allocation estimates](docs/compute-budget.md)
- [State-space rally environment and fatigue model](docs/rally-state.md)
- [Competitive PPO, historical self-play and tactical evaluation](docs/training.md)
- [Measurements and calibration pathway](docs/calibration.md)
- [Complete parameter ledger](docs/parameter-ledger.md)
- [Next training experiments and point replay](docs/next-experiments.md)
- [Reproducible synthetic results](results/README.md) and [inference-only models](artifacts/README.md)
- [First sprint and acceptance criteria](docs/first-sprint.md)
- [Research references and data sources](docs/references.md)

The initial research design is JAX-first for accelerator batching, with a separate numerical reference implementation for testing. GPU performance is a hypothesis to benchmark, not a measured result.

Run the small standard-library compute planning tool:

```sh
python tools/compute_budget.py --shots 1000000000 --shots-per-sec 2000 --gpus 4 --efficiency 0.8 --runs 20 --overhead 1.5
python -m unittest discover -s tests
```

## Phase 1 implementation

See [physics design, parameter coverage and calibration plan](docs/physics.md).

```sh
python -m pip install -e '.[jax]'
python -m unittest discover -s tests -v
python -m tools.demo_physics
python -m tools.benchmark_physics --batch 1024 --repeats 5
python -m tools.benchmark_rally --batch 128 --policy-a safe --policy-b adaptive
python -m tools.train --updates 100 --batch 128 --out runs/pilot
python -m tools.counterfactual --snapshot examples/contact_snapshot.json
python -m tools.counterfactual --inflight examples/inflight_snapshot.json
python -m tools.replay --demo --out runs/replay.html
```

## Synthetic research example

![Fatigue sensitivity from the same simulated state](results/figures/fatigue.svg)

These are model-conditioned synthetic results, not empirical coaching recommendations.

## Status

Implemented: numerical 3D ball flight, spin-coupled bounce, court geometry, heterogeneous player movement and narrow 3D forehand/backhand contact zones, four-dimensional fatigue, stochastic stroke execution, independently sampled rally states, scripted baselines, and a batched JAX environment. Four CPU training experiments and multiple held-out cross-play studies are complete; see [results](results/README.md). Learned policies have not been calibrated to professional players or validated in real-world play. Start with synthetic data. Confirm data and code rights before using third-party materials, especially for commercial purposes. No license has been selected.

For interpretable experiments, `python -m tools.train --policy-model multinomial` fits named contextual categorical action probabilities rather than hidden-layer neural policies. See [training](docs/training.md). Previous learned artifacts were generated under earlier simulator dynamics.

## Million-point experiment status

The [geometry-v3 control completed 1,000,064 points](results/million-control.md). The separate [racket-v4 branch](https://github.com/benpinoli/TennisRL/tree/racket-v4) includes physical swing/impact constraints and a safely paused 204,032-point model. Both have full resumable checkpoints and inference weights in their respective artifact folders.
