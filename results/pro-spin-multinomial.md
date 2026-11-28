# First contextual multinomial pilot under revised contact/spin physics

80 PPO updates × 128 points (10,240 points; 14,378 shot attempts); seed 43, 44 synthetic players, randomized world, historical policy opponents after update 20. Full stochastic execution (`noise=1`), margin controller, narrow strike shells, revised RPM anchors, 24-attempt cap. Wall time approximately 184 s on the local CPU (concurrent testing also ran). This is a small pilot, not a mature player.

Held-out hard-court tournament: 128 distinct synthetic snapshots, both policy assignments (256 outcomes per pairing), seed 9452, no unresolved points, full noise. Win rates for the evaluated actor:

| Opponent | Initial uniform actor | Trained multinomial |
|---|---:|---:|
| Safe | 30.1% | 43.8% |
| Deep | 35.5% | 45.3% |
| Angle | 43.8% | 54.7% |
| Adaptive | 39.1% | 50.8% |

Trained vs initial directly: 59.4% (paired 95% interval 54.3–64.5%). Mean rally lengths of trained matchups ranged from about 1.3–1.6 attempts; early termination is a major modeling/training concern. Full-noise results do not establish realistic professional tactics or stable rallies. Curated long scripted replays at noise scale 0.25 are separate demonstrations only.

A coefficient-editing example at `examples/contact_snapshot.json`: increasing the far-right target logit by 1 only in `opponent_lateral=left` raises that target probability from 6.7% to 16.2%. Against safe, 256 paired rollout seeds yield 85.5% vs 84.8% point wins (difference −0.8 percentage points, 95% bootstrap interval −2.7 to +1.2 pp). This is an uncertain simulated intervention, not evidence that real players should alter tactics. The inspection tool provides actual active feature contributions and categorical probabilities.

Reproduction:

```sh
python -m tools.train --policy-model multinomial --updates 80 --batch 128 --horizon 24 --population 44 --history-size 4 --history-interval 20 --self-play-start 20 --randomize-world --log-every 10 --save-every 20 --seed 43 --out runs/pro_spin_multinomial
python -m tools.tournament --points 128 --seed 9452 --baselines safe,deep,angle,adaptive --model initial=runs/pro_spin_multinomial/checkpoint_00000.npz --model multinomial=artifacts/pro_spin_multinomial_seed43.npz --only-learned --max-shots 24
python -m tools.inspect_policy artifacts/pro_spin_multinomial_seed43.npz --shift lateral:0:1 --feature 'opponent_lateral=left' --replicates 256
```

Before allocating large compute, validate contact acquisition with noise, shot selection distributions, spin-pace feasibility, and long-rally distributions. Compare neural and multinomial actors under identical training budgets, and introduce explicit across-point energy value before optimizing fatigue conservation.
