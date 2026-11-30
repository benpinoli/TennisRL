# E14 — shared split-step pulse, V9 pilot (no policy training)

User prefers identical split-step mechanics across players, with individual running capability, fatigue, shoe traction and a mild weight effect. Use the flight clock since opponent racket contact; no additional per-player neural policy, full-body dynamics, joint optimization, or history. Initially everyone is synchronized with the opponent and lands at 0.14s (phase variability is a later one-scalar extension, not included in this pilot).

## Shared normal-force curve

Let p(s) be a unit triangular pulse: zero before landing, 24ms rise, 96ms decay, total duration 120ms. Relative normal load during the landing-drive phase is N/(mg) = 1 + (0.14/0.12) p(s). The peaked load is 2.17 body weights, and the extra normal impulse is mg × 0.07s, matching the downward landing velocity of a symmetric 0.14s ballistic hop. The horizontal traction bound is |F_xy| ≤ μ N (a vector norm, not a separate limit for each axis), so friction acceleration scales as μg(1+1.167p). Use independent shoe traction, not ball friction; provisional hard/clay/grass .85/.68/.58.

The shared muscular peak is 12.5 (78/m)^(1/3) (1-.30 f_legs-.10 f_endurance) m/s². Mass scaling is an allometric prior (not measured split-step mass effect): fresh 60, 78, 100kg players have 13.64, 12.50, 11.51 m/s² peak respectively. The actual additional acceleration is interpolated from the individual ordinary running limit toward the lesser of shared peak and shoe traction over the pulse. No instantaneous velocity reset; use bounded dv, and position integrates actual velocity. Foot plant blends the desired force direction toward the target irrespective of the current velocity heading, but cannot teleport or rotate velocity instantaneously. Existing movement workload sees the greater acceleration; the tiny vertical hop itself is not charged explicit separate energy in this functional pilot.

Original reaction is a combined latency. Shared motor-onset credit 55ms, with motion gated by landing and recovery, separates this clock from the unchanged racket preparation clock. This is not faster visual processing or advance knowledge of the shot. Airborne phase coasts. The same shared peak / pulse / shoe cap enter the forecast with an analytical time-averaged pulse (no extra integration loop). Forecast remains an approximate reachability model, not proof of actual contact.

Modes: 0 V8 control, 1 joint earlier onset + pulse, 2 pulse without onset credit, 3 onset alone. Default mode 0: do not change training until evaluation. All force amplitudes and timing are provisional; literature supports earlier force onset and benefits of the split-step, not a direct fit to these values.

## Evidence protocol

Compare fixed final V8 actor under identical initial states, action RNG, execution randomness, and three synthetic priors. Measure first-launch and first-contact counts (paired), total return fraction, attempts, racket violations and runtime; compare original V8 executable to mode 0 to assess added overhead and confirm control. Only first returns isolate motor effects from changed subsequent actions. Do not accept merely because a hand-picked replay is rescued.

Initial global-static-traction pilot (768 points): V8 first-return 25.14%, joint 24.72%, pulse+traction without onset 21.75%, onset only 25.28%. Twelve-group test is not a claim of calibration. Applying μmg to ordinary running/braking outside the split-step was an unintended confound because those existing limits are functional effective gait bounds, not a static-weight model. Corrected prototype only gates the additional split-step boost by shoe friction and leaves ordinary running/hitter recovery unchanged. Validate on the original six seeds and six new seeds. No reward or V8 weight changes.

## Isolated boost results (1,536 paired points per mode)

| Mode | First return | All launched shots returned | Mean attempts | Points/s |
| --- | ---: | ---: | ---: | ---: |
| V8 control | 27.28% | 31.84% | 1.390 | 192.6 |
| Joint | 31.07% | 36.31% | 1.473 | 171.4 |
| Pulse only | 28.12% | 32.72% | 1.407 | 184.1 |
| Onset only | 27.63% | 32.84% | 1.408 | 176.4 |

In the joint variant, 100 otherwise unreturned first shots were intercepted and 46 previously intercepted ones were lost (net +54/1,426 launches, +3.79pp). First intended choices and launch flags identical, zero racket-speed budget violations. On the original six seeds joint +23/708; on six new seeds +31/718. The additional return opportunity is promising but not sufficient to establish a calibrated, professional defensive controller. No policy retraining. Pure per-step throughput (physical integration steps/s) 138,423→130,800 (5.5% slower); points/s ~11% lower, partly because points are longer. On the first six seeds the original V8 executable achieved 194.4 points/s and the new joint code 197.5 points/s; timing is workload- and CPU-dependent, so don't treat exact rates as universal. The mode-0 control returned the same first-contact counts and attempts as the original V8 on those seeds. Five unit tests pass (normal impulse, fatigue/mass, traction and finite dv, running limits, separate motor clock). Evidence supports the efficient shared split-step as a V9 candidate; still investigate forecast mismatch, physical calibration and longer rally quality before full training. Default remains V8 mode until a new training experiment is launched.

## E15 training launch — fixed 200k budget

User approved training the joint (mode 1) prototype. Fresh seed 51 multinomial policy, 44-player population, batch128, horizon24, identical PPO hyperparameters/opponent bank/randomized surfaces/independent state coverage to V8; staged8 backend. Geometry version 9 and split_step_mode 1 are persisted and incompatible resumes rejected. First 1,563 updates = 200,064 total points, then stop training irrespective of slice share, audit 1,536 fixed-seed self-play points under native V9 mechanics. No automatic extension. Preserve full V8 and V9 checkpoints separately. Compare return fraction, point length, faults vs no return, pace and actual stroke share; frozen pilot is not a prediction of retrained equilibrium.

Command: `python -m tools.train_slice_gate --out runs/racket_v9_200k --backup /workspace/shared/downloads/TennisRL-racket-v9-checkpoints --first-target 200000 --stop-after-first --split-step-mode 1 --simulation-chunk 8 --simulation-staged`.
