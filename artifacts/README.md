# Inference-only policies

These small NPZ files contain the JAX actor-critic weights and training metadata, exported from the local synthetic experiments. No human tracking data, optimizer state, history bank, or credentials are included. They are for reproducible simulation research, not real-player coaching.

| Artifact | Training |
|---|---|
| `seed7_initial.npz` | Randomly initialized control |
| `seed7_scripted_stage.npz` | 150 updates versus scripted opponents |
| `seed7_historical_final.npz` | 500-update historical-population pilot |
| `seed19_initial.npz` | Randomly initialized control for robustness run |
| `seed19_robust_final.npz` | 320 updates, margin controller and randomized physics |
| `seed23_coverage_final.npz` | 300 updates, broader contact prior, randomized parameters and individualized fatigue sensitivity |
| `seed31_response_final.npz` | 160-update frozen-opponent response to seed7 final, robust controller and broad state prior |
| `pro_spin_multinomial_seed43.npz` | 80-update contextual multinomial pilot, 10,240 sampled points, narrow 3D strike zones, ATP spin anchors, randomized world, historical self-play |

The first seven use the same observation schema and 96-unit two-layer network; the new multinomial pilot uses named context indicators without hidden layers. All output factorized discrete choices. The older seven were trained before the revised strike zones and RPM anchors. See [results](../results/README.md) for held-out assessment and limitations.

```sh
python -m tools.tournament --points 128 --controller margin --only-learned \
  --model legacy=artifacts/seed7_historical_final.npz \
  --model robust=artifacts/seed19_robust_final.npz
python -m tools.counterfactual --snapshot examples/contact_snapshot.json \
  --hitter-model artifacts/seed19_robust_final.npz \
  --opponent-model artifacts/seed7_historical_final.npz
```

These are not resumable training checkpoints. Full optimizer/RNG/league state is saved during your own training runs under the ignored `runs/` directory. Use `--initialize-from` for a new run initialized from an inference artifact.

The completed v3 continuation is `seed43_million_point_policy.npz` (1,000,064 points); the full resumable checkpoint is `checkpoints/seed43_point_1000064.npz`. The new racket-v4 model and version-specific checkpoints live on the [racket-v4 branch](https://github.com/benpinoli/TennisRL/tree/racket-v4).
