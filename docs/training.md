# Competitive self-play and tactical evaluation

## Training objective

A point begins at an explicit contact state; no serve or preceding match history. The learner receives +1 for a terminal point win and -1 for a loss. No preference for particular shots, high spin, court geometry, recovery, or shorter rallies is included in the reward. Unresolved numerical limits are excluded from learning and reported separately. The pressure and fatigue context is sampled independently of the point.

The first learner is a two-hidden-layer JAX actor-critic. Its seven factorized categorical heads jointly choose depth, lateral target, pace, spin mode, stroke family, recovery depth, and recovery lateral position. The continuous intention kernel remains the underlying interface. PPO uses Monte Carlo terminal returns, a value baseline, clipping, gradient clipping, entropy regularization, and an Adam optimizer. It trains only on learner-side decisions; opposing policy decisions are masked. Role assignments and initial hitters are randomized.

## Population schedule

- Begin against independently sampled scripted safe, deep, angle and adaptive baselines; random policy is a held-out negative control.
- Introduce historical neural policy snapshots at a configurable update, sampled from a bounded rolling bank. Opponents are frozen during an update.
- Sample heterogeneous profiles from overlapping synthetic archetype distributions, including height, pace, spin, precision and fatigue heterogeneity.
- Optionally randomize ball, air, wind, surface and execution parameters per rollout batch. Optionally use the broader contact prior and individualized fatigue impairment thresholds.
- Keep separate held-out evaluation seeds and profiles. A good training win rate is insufficient: report cross-play and simulator-variant transfer.

This is population-based checkpoint self-play, with a restricted meta-game solver and explicit frozen-opponent response training. The solver estimates a minimax mixture over completed cross-play payoffs, and the trainer now accepts the mixture and matching frozen checkpoint labels. Automatically iterating response-oracle expansion to convergence remains future work. Restricted exploitability is not global exploitability against arbitrary policies.

## Reproduce

```sh
python -m pip install -e '.[jax,calibration]'
python -m unittest discover -s tests -v

# First pilot configuration: earliest-intercept controller, fixed hard court.
python -m tools.train --updates 500 --batch 256 --horizon 24 --seed 7 \
  --population 88 --history-size 8 --history-interval 25 --self-play-start 175 \
  --historical-fraction .40 --controller earliest --save-every 50 --out runs/pilot_seed7

# Recommended robustness protocol: conservative intercept, wider initial states,
# domain variation and individualized fatigue sensitivity.
python -m tools.train --updates 400 --batch 192 --seed 23 --horizon 24 \
  --population 110 --history-size 8 --history-interval 20 --self-play-start 120 \
  --historical-fraction .45 --learning-rate .0004 --entropy .075 \
  --controller margin --randomize-world --coverage --fatigue-response-spread .18 \
  --compact-factor 3 --save-every 50 --out runs/robust_trial
```

The benchmark is CPU/GPU agnostic. A fixed-shape optional compaction uniformly subsamples valid decisions only if capacity is exceeded. Otherwise it preserves all valid decisions and avoids MLP work on many padded samples.

### Resume a preempted job

Checkpoints are atomically written NPZ files (no pickle) containing network weights, Adam moments and count, RNG key, policy history bank, cumulative point/shot counters and configuration. Resume counts additional updates and requires matching experimental parameters. Metrics later than the last saved checkpoint are archived rather than counted twice. SIGTERM or SIGUSR1 requests a checkpoint at the end of the current update. Hard termination can lose work since the most recent save.

See [Slurm script](../scripts/slurm_train.sh). It verifies a GPU is available rather than accidentally consuming CPU hours. Adjust account/partition, module and CUDA environment to BYU allocation and official [JAX installation guidance](https://docs.jax.dev/en/latest/installation.html). No cluster job has been submitted yet.

## Cross-play

```sh
python -m tools.tournament --points 256 --seed 9001 --controller earliest \
  --model initial=runs/pilot_seed7/checkpoint_00000.npz \
  --model final=runs/pilot_seed7/checkpoint_00500.npz \
  --out runs/paired_tournament.json
python -m tools.solve_metagame runs/paired_tournament.json --out runs/metagame.json
```

Each pair evaluates both assignments to court sides on the same base snapshots and seeds. A 256-snapshot comparison is 512 points. Paired bootstrap over base snapshots provides descriptive 95% intervals; unresolved points are reported and excluded from rates. Models can be evaluated under changed receiver controllers, surface, wind, fatigue ranges and contact coverage. Greedy policy evaluation is optional; stochastic sampling is the default. Do not select a best policy on the final held-out test set without a separate validation set.

## Counterfactuals and fatigue dimension

```sh
python -m tools.counterfactual --snapshot examples/contact_snapshot.json \
  --replicates 128 --validation-replicates 256 --screen 20 --top 5
python -m tools.fatigue_sweep --snapshot examples/contact_snapshot.json \
  --side hitter --replicates 128 --out runs/fatigue_sweep.json
```

Force a first action, then use the chosen baseline or learned continuation policy on both sides. All candidate actions use common sampled keys to reduce variance. An independent validation key set evaluates the preselected screening leader and other top candidates. The example state can be edited directly, with incoming spin, ball/players positions and velocities, fatigue vectors, readiness and pressure. The fatigue sweep holds the other snapshot dimensions fixed, and changes legs, upper body, coordination or endurance independently; it does not reconstruct match history.

These probabilities describe the current simulator and continuation policies, not actual players or experimentally proven advice.

## Initial results and limitations (2026-11-28)

In the first 500-update CPU-only pilot: 128,000 points and 220,122 attempted shots. Held-out role-balanced tournament used 256 new base snapshots, giving 512 points for each matchup. The final policy beat the four scripted baselines between 56.1% and 65.8%, initial untrained policy 71.5%, and random policy 73.2% in the original environment. The restricted finite meta-game selected the final policy.

**Important robustness finding:** against the improved margin-based receiver controller, the same final policy scored 62.7% versus safe, 48.6% versus deep, 50.2% versus angle, and 51.4% versus adaptive. Thus part of its apparent advantage was simulator-controller specific. This is exactly why out-of-model transfer must be tested before scaling or interpreting a learned strategy. The correction preserves the earliest controller for reproducibility and defaults to a more conservative full-flight intercept plan for future runs.

The present network has factorized action heads and idealized visible tracking. Policy entropy can collapse toward a narrow action combination; report this explicitly, and consider more diverse opponents, stronger entropy schedules, autoregressive heads, learned receiver control and PSRO best-response populations. No professional player calibration or proof of real-world tactical value yet.

## Frozen response oracle and value calibration

```sh
# Use the column_distribution from a solved tournament, with each named
# neural policy loaded as a fixed opponent. Scripted labels are built in.
python -m tools.train --updates 160 --batch 192 --seed 31   --frozen-model historical_stage=artifacts/seed7_historical_final.npz   --opponent-mixture examples/frozen_mixture.json --historical-fraction 0   --controller margin --randomize-world --coverage --fatigue-response-spread .18   --out runs/frozen_response

python -m tools.calibrate_value artifacts/seed19_robust_final.npz --snapshots 128 --replicates 4
python -m tools.validate_simulator --points 128 --coverage
```

The frozen response samples the declared mixture; immutable checkpoints are fingerprinted on resume. The critic calibration audit compares predicted point-win values to held-out simulation outcomes with the declared opponent distribution, reporting Brier score, log loss and reliability bins. This is a diagnostic under that distribution, not actual-player calibration.

The [results report](../results/README.md) records all four experiments, transfer and fatigue tests; the [model artifacts](../artifacts/README.md) make evaluation possible without rerunning training.

## Interpretable contextual policy

Use `--policy-model multinomial` to train independent categorical action heads with no hidden layers. Each head uses `softmax(b + W^T phi(s))`, where `phi` is a named indicator feature vector of the observed ball/contact, player speed, opponent position and movement, individual fatigue components, pressure and surface, plus selected explicit pairwise interactions. PPO still optimizes point victory. `python -m tools.inspect_policy --help` shows how to inspect probabilities and alter a logit coefficient for paired simulated comparisons. Different architectures cannot share a stacked policy bank; compare homogeneous populations separately. This is a conditional multinomial/logistic model, not LDA. Dirichlet priors could smooth empirical frequency estimates; they do not replace reward optimization. Binning and additive, independent heads limit expressiveness, particularly for correlated shot combinations and narrow state boundaries. More explicit interactions or autoregressive categorical heads are natural next steps. Checkpoint transfer is not a substitute for validation. See [spin anchors](spin-calibration.md).
