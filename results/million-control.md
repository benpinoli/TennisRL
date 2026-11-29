# Completed one-million-point control (geometry v3, seed 43)

The original run reached **1,000,064 sampled points, 7,813 PPO updates and 1,426,426 shot attempts** without changing the point win/loss reward or physics. The final model is preserved in `artifacts/seed43_million_point_policy.npz` (inference) and `artifacts/checkpoints/seed43_point_1000064.npz` (complete optimizer, RNG, historical bank, parameters and metadata). The full checkpoint SHA-256 is `6ddfa5bc7d48b2117d0a539e133aeb498be211f7037e605818954350e28e0030`. The local continuation took about 13,819 seconds (~3.84 hours) including other concurrent diagnostic work. Checkpoints at intermediate point counts are on main.

## Held-out results

128 held-out snapshots, both policy roles, 256 outcomes per pairing, seed 9452, full noise on hard court:

| Opponent | Win rate |
|---|---:|
| Safe | 55.9% |
| Deep | 54.7% |
| Angle | 60.9% |
| Adaptive | 58.2% |
| 10,240-point pilot | 61.3% |

The controlled positional probe estimated 89.6% open-court target choice and 90.2% choice against opponent movement, but average pace intent remained at 22.05%, essentially the minimum. The independent target/pace/spin heads and simulator made slow shots an attractive solution. Longer training did not fix the missing physics.

Unselected self-play of the final v3 policy on 512 held-out standard contact snapshots and 512 broader snapshots, full noise (seed 12023):

| State prior | Mean attempts | Median attempts | Return fraction | Mean launch mph | Maximum mph | 85+ mph unreturned |
|---|---:|---:|---:|---:|---:|---:|
| Standard | 1.58 | 1 | 38.1% | 33.7 | 51.2 | 0 |
| Broad | 1.44 | 1 | 32.3% | 35.4 | 60.5 | 0 |

The result is an informative negative control for realistic attacking pace. It does not establish that slow tennis is optimal in real play. See [racket-v4](https://github.com/benpinoli/TennisRL/tree/racket-v4) for the separate physically constrained racket/impact experiment and its paused checkpoint at 204,032 points. The two models are intentionally not interchangeable, and their sampling distributions and dynamics differ. No real-world coaching claim is established.
