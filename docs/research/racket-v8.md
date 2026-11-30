# V8: axis-specific stochastic shot execution

## E12 preregistration

V7's matched noise study found that its high-effort near-line forehand can reach about 79 mph but incurs 28/252 outs; reducing lateral SD alone to 30% lowered outs to 8/252, with the other error scales and physical constraints unchanged. The frozen V7 policy did not choose faster shots at zero noise. E12 tests whether training with a revised lateral error model improves tactical power and diversity without adding tactical rewards. This is a **provisional elite-player prior**, not a fitted ATP covariance.

Let p = intended effort, d_raw = V7 unclipped difficulty, d = clip(d_raw,0,3), and M = the original error multiplier. Replace only the lateral multiplier by

    M_lat = 0.37 M [1 + clip(d_raw - 0.30 p², 0, 3)] / (1 + d).

Thus the lateral effort coefficient falls from 0.35 to 0.05, and the base lateral SD scales by 0.37. For the default well-prepared 79 mph forehand, the old 0.508m lateral SD becomes about 0.156m, corresponding to a marginal Gaussian 95% interval of roughly ±1ft. Low-effort accuracy also improves; all strokes retain their relative base accuracy and sensitivity to fatigue, movement, pressure, height, reach, incoming ball and preparation. Depth, speed, spin SDs, correlation coefficient (.18), random missed-contact probability, movement, swing budgets, collision physics, fatigue, perception noise, action space, and point-win reward unchanged. This is a joint lateral-amplitude/pace-slope intervention; separate ablations are needed for attribution. World flag `lateral_noise_model=0` reproduces the V7 equation, default 1 is V8. Model checkpoints mark geometry_version 8 and reject exact V7 resume.

## Training

Fresh multinomial actor/critic, seed 51, matched 44-player synthetic population, 128 points/update, horizon 24, 4 historical policies, 20-update snapshot cadence, history self-play starts update 20, 45% historical fraction, same PPO learning rate/entropy/epochs, same randomized surfaces and independent-state coverage. Staged8 numerical backend. Zero changes to reward. Fresh weights (not warm-started from a V7 policy already concentrated on slices).

V7 was already beyond 500k when the pause request arrived; gracefully stopped at 792,192, with complete optimizer/RNG/opponent bank saved and checksum-verified. The 499,200 and 502,400 checkpoints are retained, with 499,200 as the primary matched-budget comparison. Do not delete any V7 checkpoints or restart its controller. V8 uses its own run and backup paths. The previous 1M/5M conditional slice gate is carried forward for V8: evaluate 1,536 synthetic held-out points at 1,000,064 points; extend to 5,000,064 iff >50% launched slices and reassess. Use native execution model for the checkpoint (explicit cross-model audit available); optionally also evaluate a common execution model to distinguish policy from environment effects. Intermediate comparisons at 200k and 499,200 if requested. No claims of empirical validity until measured target drills.

Primary outcomes: native point outcome distributions, slice share, groundstroke speed, 80/85mph legal shots and unreturned shots, rally distribution, physical budget violations. Record training-point and wall-time budgets. E12 is successful only if the learned policy improves speed and strategy, not merely smaller simulated target scatter.

## E12 mechanical check before rollout

Two regression tests passed: V8 changes only the sampled lateral target coordinate under identical PRNG and action, leaves difficulty and miss probability equal, and V7/V8 execution is exactly equal at zero noise. A 256-replicate matched near-line forehand check confirmed the modeled prior: default high-effort lateral SD 0.15582 m (V7 0.5078 m); depth SD .76168m unchanged. Default actual landings within ±1ft 94.05% of ground-reaching shots. In the heterogeneous low-fatigue population V8 launches 252/256, legal 244, out 8, net 0, speed 79.06mph, within ±1ft 91.27%; V7 had 252 launches, 224 legal, 28 out, 0 net, speed 79.06mph. At .22 effort V8 default lateral SD .15077m, confirming much weaker pace dependence. Results `results/hypotheses/v8_execution_noise_line.json`. This validates implementation of the selected provisional prior, not its empirical validity or the learned policy.
