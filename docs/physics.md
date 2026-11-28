# Phase 1: ball physics and morphology

## Convention and model

SI units. The origin is the center of the court at ground level. x is longitudinal, y lateral, z vertical. State is a 9-vector: ball center (m), translational velocity (m/s), and angular velocity (rad/s). The helper `make_state` accepts a three-component RPM vector. The right-hand rule means positive y spin when traveling toward positive x is topspin; reverse sign when traveling toward negative x. Sidespin curves the ball horizontally. Mixed-axis, zero spin and wind-relative flight are supported.

Aerodynamic model: gravity, quadratic drag, Magnus force perpendicular to relative velocity and spin axis, saturated lift coefficient dependent on transverse spin ratio, exponential angular decay. Quadratic drag continuously dissipates kinetic energy relative to still air; the ball can nevertheless gain speed during descent due to gravity or receive energy from wind. This is distinct from the discrete bounce loss. Temperature and altitude can determine air density; a measured density overrides the dry-air approximation. Ball radius, mass, drag, lift slope/limit, inertia ratio and spin decay are independently tunable for ball types and wear. We do not yet fit wear as a dynamic state.

A fourth-order Runge–Kutta integrator advances free flight at configurable resolution (default 240 Hz). The earliest detected ground or net crossing is interpolated within a step. Court geometry uses ITF singles dimensions, including net height and service boxes. Line calls use inclusive rectangle bounds and optionally a configurable contact patch radius. The linear net profile and center-plane collision test are approximations; tape lets, post collisions, deformation, severe grazing contacts, doubles and full scoring are future work.

## Bounce: translational and rotational velocities are coupled

Resolve normal restitution, then compute contact-point slip as translational velocity plus angular velocity crossed with the contact vector. A frictional impulse opposes slip, capped by the Coulomb limit. It changes both linear and angular momentum using a configurable rotational inertia ratio. A separate tangential-retention coefficient models additional deformation losses. This allows surface-specific effects on speed, bounce angle, spin transfer and rebound height.

Hard, clay and grass are **illustrative configurable priors**, not measured court coefficients. High topspin can sometimes transfer rotational energy into forward translational velocity, even though total kinetic energy does not increase under this passive model. The tests verify dissipation across representative and randomized incoming velocities and spins. Do not impose an arbitrary constant percentage speed loss; measure conditional distributions against tracking or controlled ball-launch experiments.

## Player variation

`Player` contains height, mass, wingspan, racket reach, shoulder and crouch fractions, minimum contact height, jump height, maximum speed, acceleration, braking, reaction delay and stroke preparation time. Height and wingspan affect the vertical contact envelope and coupled horizontal reach. Stationary-start acceleration-limited movement and contact checks are implemented, including a JIT/vmap helper supporting heterogeneous Player parameters in a single batch. Mass and braking are recorded for the subsequent moving-player model, not yet active in this reach approximation.

## Parameter coverage and next steps

| Family | Implemented now | Planned calibration / expansion |
|---|---|---|
| Ball | 3D position, velocity, spin, radius, mass, drag, Magnus, spin decay, inertia | Speed/spin-dependent fitted coefficients, ball wear, seam and felt effects |
| Court/environment | Singles dimensions, service boxes, net profile, surface restitution/friction/tangential retention, wind, density, altitude, temperature | Empirical speed/spin-angle bounce maps, contact patch, wind variability, tape lets |
| Anthropometry | Height, mass, wingspan, racket reach, configurable shoulder/crouch height, jump | Limb segment lengths, center of mass, handedness, posture and dynamic reach |
| Movement | Stationary-start maximum acceleration/speed, reaction and preparation delay, reach; braking parameter stored | Velocity-aware directional acceleration, deceleration, turning, lateral movement, balance, recovery |
| Stroke mechanics | Ball-flight state supports arbitrary spin/velocity and player contact range | Intention-to-execution distributions per stroke, preparation, error covariance, energy, spin/pace ceiling, racket-face/strings/contact location |
| Endurance | Not yet active | Leg/upper-body/coordination/endurance fatigue, recovery and repeated-sprint capacity |
| Perception and latent states | Reaction-time parameter | Anticipation, noisy trajectory estimation, motor precision, pressure and risk proxies with posterior uncertainty |
| Tactics | In/out and service-box tests, second bounce | Point/match state, legal serve/return, scoring, action and observation models, opponent and recovery strategies |

The long-term [research plan](research-plan.md) remains the complete scope. These models are deliberately adjustable rather than assuming identically sized players or a universal shot error.

## Verification and performance

```sh
python -m pip install -e '.[jax]'
python -m unittest discover -s tests -v
python -m tools.demo_physics
python -m tools.benchmark_physics --batch 1024 --repeats 5
```

NumPy uses double precision and a scalar reference loop; JAX shares pure numerical kernels, uses JIT compilation, vmap and a bounded while loop for batches. Analytic vacuum and quadratic-drag speed-decay checks, spin direction tests, timestep convergence, dissipative collision checks, court-line fixtures and reference parity provide numerical verification, **not empirical validation**. JAX supports distinct state and target side per batch; surface and ball parameters in the current batch helper are shared. Use nested vmap for heterogeneous parameter batches. No differentiability guarantee at discrete events. Only finite valid airborne launch states and positive physical parameter bounds are supported.

The benchmark times first flight, line call and second flight after legal landings. Compilation is reported separately and all measured calls synchronize device completion. This is not full RL training throughput. Change resolution only after checking accuracy against finer trajectories.

### Initial local CPU benchmark

Measured using JAX 0.12.1, float32, 240 Hz steps, seeded synthetic initial shots. CPU only; these are ball-only throughput, not GPU or end-to-end RL measurements.

| Batch | Median synchronized time | Physics shots/s |
|---:|---:|---:|
| 256 | 0.079 s | 3,247 |
| 1,024 | 0.307 s | 3,335 |
| 4,096 | 1.664 s | 2,462 |

Compilation time is reported separately by the tool; hardware and contention will affect performance. Future profiling on BYU GPUs should repeat the same workload and then include player movement, stochastic execution, policy inference and training updates.

## Sources

- [ITF Rules of Tennis (2026)](https://www.itftennis.com/media/7221/2026-rules-of-tennis-english.pdf), court dimensions and rules.
- Cross and Lindsey, [Measurements of drag and lift on tennis balls in flight](https://doi.org/10.1007/s12283-013-0144-9), Sports Engineering (2014), empirical motivation for drag and spin-dependent lift.
- [Aerodynamics of spinning and non-spinning tennis balls](https://shura.shu.ac.uk/634/), wind tunnel data and effects of ball wear.

Initial coefficients are illustrative and not fitted to these studies. A physics calibration dataset, especially incoming/outgoing velocity and angular velocity at bounces across surfaces, is a high priority before policy research.
