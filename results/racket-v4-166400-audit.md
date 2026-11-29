# Racket-v4 early population and returnability audit (166,400 points)

The immutable checkpoint is `artifacts/checkpoints/seed47_racket_v4_point_166400.npz`. Physical parameters are a fixed training population of 44 synthetic profiles (seed 1047, four per archetype), while body/racket and fatigue states evolve. The actor is shared and conditioned on state/capabilities; no named professional has been calibrated, and no per-player fine-tuning has been performed.

## Shot speed by archetype

In 4,096 independent held-out points using the fixed synthetic profiles, with the 166,400-point policy on both sides (hard, clay and grass, full noise, standard and broad contact priors), 36 launched strikes reached 85 mph or faster; 29 were terminal, in-court, unreturned shots. This audit does **not** recover identities of historic training shots.

| Archetype | 85+ mph launches | Unreturned 85+ mph | Maximum launch mph |
|---|---:|---:|---:|
| Explosive shotmaker | 13 | 11 | 99.0 |
| Aggressive baseliner | 8 | 7 | 92.1 |
| Big power | 7 | 5 | 88.6 |
| Flat striker | 7 | 6 | 98.6 |
| All court | 1 | 0 | 94.3 |
| Other six archetypes | 0 | 0 | varies |

Player #9 (explosive shotmaker) had seven 85+ mph strikes and six unreturned, max 99.0 mph; player #32 (flat striker) reached 98.6 mph. These rare tails are consistent with differing synthetic capacities; ordinary shot speeds remain much slower than ATP tracking means. The speed audit is unselected and counts every launch, not just highlight rallies.

## Why most points are short

A separate 512-state *paired first-shot* probe held the intended action and random key fixed, compared the actual independent sampled opponent to a neutral opponent centered 10.5 m from the net, and varied execution/perception noise. For legal launches, return fractions were:

| Receiver location | Zero noise | Full noise |
|---|---:|---:|
| Independent sampled position/momentum | 166/438 = 37.9% | 148/410 = 36.1% |
| Neutral baseline, centered and stationary | 380/438 = 86.8% | 288/412 = 69.9% |

This intervention changes initial receiver position/velocity/readiness/racket origin only, holding shot intent fixed (it is not an alternative full trained policy). As a state-space research distribution, random opponent configurations intentionally include exposed and difficult positions. It is not a probability model of typical professional middle-of-rally configurations. At full noise, the centered receiver's forecast found 330 potential windows among legal launches, but 59 did not return despite an estimated reachable window. Thus movement/perception execution and the conditional state distribution are still key calibration priorities. Do not force longer rallies through reward shaping. Validate realistic initial states and returnability separately, and let shot choices learn from point wins.

Reproduce:

```sh
python -m tools.evaluate_player_speeds artifacts/checkpoints/seed47_racket_v4_point_166400.npz --chunks 8 --batch 512 --out runs/racket_v4_million/player_speed_audit.json
python -m tools.probe_returns
```

### Full-point sensitivity at 192,000 points

A separate 512-point-per-condition self-play audit used the 192,000-point checkpoint and full Gaussian noise. The current independent contact sampler produced mean 1.58 attempts (median 1), 38.5% returns; centering only the receiving player's initial position, readiness and racket pose increased this to 2.30 (median 2), 60.0%; a jointly neutral baseline prior with both players near the baseline and plausible groundstroke preparation produced 2.63 (median 2), 65.1% returns. Neutral-baseline self-play had three unreturned 85+ mph strikes and a 53.2 mph mean forehand. These are unselected samples, not curated demonstrations. They show sensitivity to the starting distribution, not experimental proof of real-world validity. Neutral-state evaluation leaves the ongoing training sampler unchanged. See `python -m tools.evaluate_state_priors artifacts/checkpoints/seed47_racket_v4_point_192000.npz --out runs/racket_v4_million/state_prior_audit.json`.
