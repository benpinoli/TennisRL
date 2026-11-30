# E11 — stroke execution covariance and pace penalty (diagnostic, no live changes)

**Hypothesis H1c refinement:** current lateral target spread and the common speed-dependent error multiplier may over-penalize attacking shots near lines. Distinguish intended stochastic target from realized first bounce, conditional performance from learned action choice, and lateral versus depth noise. The experiment is synthetic, not an empirical fit.

## Current implementation

`tennisrl/env/action.py` computes difficulty d from reach, height, movement, incoming speed/spin, wrong side/family, effort (0.35 p²), insufficient preparation, and clips d to [0,3]. Multiplicative error M = fatigue-error × (1+d) × (1+pressure-sensitivity×pressure) × side-error / timing-precision. For baseline forehand, target depth/lateral SD coefficients are .48/.32 m, pace SD .025 of desired horizontal speed, spin SD 150 rpm per axis. Backhand .58/.39 m; slice .52/.36 m. Effective target covariance is (noise_scale M)² times [[depth², .18 depth lateral], [.18 depth lateral, lateral²]]. Its determinant is proportional to (noise_scale M)^4. Independent Gaussian pace/spin noise goes into the inverse solver, which attempts to compensate by aiming the sampled target. A separate Bernoulli failed-contact probability grows with (1+d)²; zero noise removes it, but any positive noise scale keeps it. Racket budgets, timing constraints, and physical net/out events are retained.

## Matched trials

256 replicates per cell, fixed seed 41123. Controlled contact at .62 standing height, .65 s preparation, stationary, eye-level ready, 19 m/s incoming and 2200 RPM. Default fresh player and low-fatigue heterogeneous synthetic population. Normal topspin intent .4. Controlled full-noise default-player forehand at 22% versus 95% effort: pace ~43.3 vs 79.0 mph, target lateral SD 0.412 vs 0.508 m, depth SD 0.618 vs 0.762 m, target covariance determinant 0.06281 vs 0.14474 m^4 (2.30×). The latter yields 95% marginal target interval ±0.995 m (3.27 ft); 45.2% of actual ground landings within one foot laterally. At 95% target effort, population: 243/256 legal at full noise (112 legal ≥80 mph) vs 256/256 at zero noise (129 ≥80 mph). Aim 10.4m downcourt / 1.7m lateral, full noise 9 outs, no net faults; quarter noise removed those outs but also scaled pace, spin, depth, receiver noise and kept random-contact misses. A near-sideline aim (10.4m,3.35m) is more sensitive:

| 95% effort; same 256 players/states/keys | Launched | Legal | Out | Net | Actual landing within ±1 ft laterally |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full original noise | 252 | 224 | 28 | 0 | 42.1% |
| Full noise, lateral coefficient ×.30 only | 252 | 244 | 8 | 0 | 92.1% |
| All Gaussian SD ×.25 | 252 | 252 | 0 | 0 | — |
| Zero noise, also removes missed contacts | 256 | 256 | 0 | 0 | — |

The lateral-only change preserves depth/pace/spin SD, physical constraints, and random failure; mean launch speed remains 79.06 mph. It is an informative sensitivity test, not calibrated covariance or a reason to adopt magical precision. At full noise high effort, 252 launches include 28 outs, vs 16 at low effort. The 30% lateral-only test is motivated by the user's ±1 ft criterion: 95% lateral Gaussian interval ±1 ft corresponds to SD .1555m, not a hard bound. The heterogeneous population has median target lateral SD .1640m after the test intervention. Actual landing distribution includes outs, but is conditional on successful contact and reaching ground.

## Frozen policy, not retraining

Same 422,400-point saved V7 actor, 384 held-out points, same seed 12023 and original evaluator:
- full noise: 671 launches, 58.3% slices, mean 33.2 mph, maximum 51.7 mph, 0 ≥80 mph; 2.07 attempts/point.
- noise=0: 1,602 launches, 80.0% slices, mean 31.5 mph, maximum 49.1 mph, 0 ≥80 mph; 4.51 attempts/point, 6.25% unresolved at horizon.

Thus capable, well-prepared forced forehands coexist with a slow learned policy. A frozen-policy noise ablation does not test whether retraining under reduced execution noise would discover faster shots. Noise=0 also removes random missed contacts and receiver perception noise, changing state visitation and rally lengths.

## External empirical anchors and next hypothesis

- Landlinger et al. (2012), [Differences in ball speed and accuracy of tennis groundstrokes between elite and high-performance players](https://doi.org/10.1080/17461391.2011.566363): six ATP professionals and seven high-performance youth players, 1,040 shots; faster players were not demonstrably less accurate. Between-player comparison is not a within-player causal pace effect.
- Iino (2024), [Mechanisms of speed-accuracy trade-off in tennis topspin forehand of college players](https://doi.org/10.1080/14763141.2024.2381105): directional depth trade-off observed but not lateral, for machine/slow-fed subelite college forehands. Suggests modeling axis-specific pace effects.
- Furuya et al. (2025), [Ability to control forehand groundstroke of skilled tennis players](https://doi.org/10.1371/journal.pone.0326608): ten top-level college players, deep vs short target depth SD 1.98 vs 1.65 m; depth variance greater than lateral. These are conditional trial statistics, not estimates for ATP professionals or all match states.

Do not infer pro lateral SD=.1555m as established. Fit separate athlete-specific lateral/depth/pace/spin noise and dependence on effort/height/fatigue, measuring actual bounce covariance and net/out separately in controlled target drills. Next controlled policy test: unchanged reward and dynamics; vary lateral SD alone and the lateral effort coefficient separately, compare paired point payoffs and then matched-seed training. Preserve E10 live and its 1M/5M gate.

Reproduce: `python -m tools.diagnose_execution_noise --n 256 --out noise.json`; `--aim 10.4 3.35 --paces .22 .95` for line; add `--noise-levels 1 --lateral-scale .3` for isolated lateral ablation. Summary `results/hypotheses/v7_noise_forehand_summary.json`; frozen-policy audit `v7_realism_422400_noiseless.json`.
