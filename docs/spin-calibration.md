# Professional spin anchors (ATP groundstrokes)

This revision separates the **ordinary intended topspin** of a stroke from its physical execution ceiling. Public tracking summaries report average forehand/backhand spin, not complete conditional RPM distributions or maximum human capabilities. The following numbers are useful priors, not fitted player digital twins. Published tracking cohorts differ, so do not pool them as if they were one dataset.

| Source | Reported forehand RPM | Reported backhand RPM |
|---|---:|---:|
| [ATP, Alcaraz 2024 insights](https://www.atptour.com/en/news/alcaraz-2024-insights) | Tour 2,708; Alcaraz 3,208 | Tour 1,775; Alcaraz 2,005 |
| [ATP, Sinner 2024 insights](https://www.atptour.com/en/news/sinner-2024-insights/) | Tour 2,708; Sinner 3,049 | Tour 1,977; Sinner 2,235 |
| [ATP, Fonseca 2025 insights](https://www.atptour.com/en/news/fonseca-infosys-atp-beyond-the-numbers-march-2025) | Tour 2,844; Fonseca 3,019 | — |
| [US Open, Alcaraz's Nadal-like game (2021)](https://www.usopen.org/en_US/news/articles/2021-08-30/carlos_alcaraz_playing_a_nadallike_game.html) | Tour 2,680; Nadal 3,251 | — |
| [ATP, Nadal tribute](https://longform.atptour.com/rafael-nadal-retirement-longform-tribute/) | Nadal about 3,200, spikes around 4,000 | — |
| [WTA, Swiatek–Nadal comparison](https://www.wtatennis.com/news/4025294/why-the-swiatek-nadal-connection-is-a-story-of-mutual-admiration) | Swiatek about 3,200; Nadal peaks near 5,000 | — |

For comparison, the [Australian Open WTA forehand comparison](https://ausopen.com/articles/news/sabalenka-v-rybakina-battle-fearsome-forehands) reports Rybakina at 2,286 RPM, 165 above that top-100 cohort's average (2,121); Sabalenka at 2,341. These ATP-based defaults should not be silently applied to a WTA population; fit the stroke-specific priors to the target group. Nadal is an excellent high-spin reference, not a proven universal RPM record holder.

## Simulator settings

| Synthetic profile / stroke | Ordinary (action `0.40`) | Heavy (action `0.82`) | Ceiling (action `1.0`) |
|---|---:|---:|---:|
| ATP-reference forehand | 2,750 | 3,905 | 4,400 |
| ATP-reference backhand | 1,850 | 2,795 | 3,200 |
| Heavy-topspin forehand (center) | 3,218 | 4,569 | 5,148 |
| Flat-striker forehand (center) | 2,063 | 2,929 | 3,300 |

Ceilings and archetype scaling are engineering priors, not published maxima. Population sampling varies both anchors; other strokes' RPM parameters are synthetic, pending measurements. Flat, negative backspin, axial spin and sidespin remain separately selectable. The pure-topspin intent is piecewise linear from flat to ordinary to ceiling, not a fraction of maximum. Gaussian execution noise and fatigue alter actual RPM; flight decay and court collision further alter spin. Reported spin rates are used as approximate topspin-dominant anchors because the full measured spin vectors are not published in these reports.

Direct point-state initialization uses a signed spin mixture aligned with incoming flight: 78% topspin around 2,200 RPM, 12% slice around −1,800, and 10% low/flat around 350, with broad Gaussian variation, mixed axes and clipping. This is an explicit exploratory contact-time prior, **not** an empirically measured post-bounce distribution. Tune against tracking data when available. An independent point has no requirement to reconstruct earlier shots.

## Aerodynamics

The 3D spin vector drives Magnus acceleration via `omega × v_relative`. The default lift curve is `C_L = min(0.9 R |omega_perp| / |v_relative|, 0.42)`. In still air, a horizontal 25 m/s ball with 3,000 RPM of pure topspin has instantaneous downward acceleration around 1.92g (gravity plus Magnus, zero vertical drag at that instant). Backspin reduces downward acceleration; sidespin curves laterally. At lower speed the absolute force is smaller. The aerodynamic coefficients remain provisional: [Cross & Lindsey, Measurements of drag and lift on tennis balls in flight](https://doi.org/10.1007/s12283-013-0144-9) motivates the model form, but raw flight/bounce measurements are still needed to fit the coefficients. Do not fix effective gravity to twice g regardless of speed and spin.

Existing checkpoints trained with earlier contact and spin physics can be transferred for experiments, but must be retrained and evaluated under the new dynamics before interpreting their strategies. `geometry_version=3` guards exact training continuation against older simulators.
