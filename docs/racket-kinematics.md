# Next physical constraint: preparation, swing and impact

This is a proposed simulator revision, **not active in the ongoing one-million-point geometry-version-3 control run**. Do not change an existing run's physics or reward in place. The current model reserves a stroke-specific preparation duration after visual reaction and applies generic height/difficulty effects; it does not evolve a physical racket from one side of the body to the other. The current outgoing spin bounds are mostly stroke- and fatigue-specific, not a jointly feasible speed/spin envelope conditioned on contact height and available swing time.

## Functional racket state

For each player add a body-relative racket state `(r, u, n, grip, phase)`: racket-head position and velocity, face normal, grip/stroke side, and phase (ready, takeback, forward swing, follow-through). Relative shoulder positions, dominant/non-dominant length, effective racket length, body yaw and allowable wrist/shoulder trajectory define feasible racket configurations. These are functional control variables, not a full-muscle humanoid model. Initialize them directly when sampling a contact or airborne state, rather than requiring a preceding point. Carry them between contacts; a racket cannot teleport back to neutral at a change of hitter.

1. The receiver's noisy visual evidence is delayed by a player-specific sensory decision time. Anticipation can begin preparation earlier under uncertainty, rather than seeing the future ball path perfectly.
2. Once sufficient evidence arrives, choose an intended stroke side and a feasible takeback path. Racket preparation and footwork can run concurrently; reaction time is not identical to either.
3. Move racket and body with bounded acceleration, speed, rotation and reach. If the ball arrives before the full swing is possible, choose a compact block/volley or fail to make legal contact. If already prepared, exploit that state rather than repeating the same fixed preparation time.
4. At contact, require the racket head and ball to coincide within the narrow 3D strike zone, subject to physical racket-face orientation and timing tolerance. Consume swing workload and preserve racket momentum during follow-through/recovery.

## Time and speed envelope

For a segment of length `d` whose endpoints have zero velocity, an acceleration limit `a` and speed limit `u_max` imply a minimal triangular or trapezoidal travel time:

    t_min(d) = 2 sqrt(d/a)                   if d <= u_max^2/a
             = 2 u_max/a + (d-u_max^2/a)/u_max otherwise

A forward swing with starting normal/tangential velocity `u_0`, remaining swing length `L` and available time `T` has a reachability bound on speed:

    u_contact <= min(u_max, u_0 + a T, sqrt(u_0^2 + 2 a L))

Use vector constraints and signed velocity when movement or stroke reversal is important. Reaction, preparation, reversal, swing, and contact all consume time. The racket state, current movement and trial stroke determine the remaining feasible swing; no hardcoded near-net reward or arbitrary prohibition on net play is required.

## Joint pace and spin feasibility

Use a collision response rather than allowing the actor to independently request incompatible outgoing velocity and spin. Normalize the racket-face normal `n`. An approximate effective mass `M` and normal coefficient of restitution `e` give the one-dimensional normal velocity component after impact:

    v_ball_out,n = ((m_ball - e M)/(m_ball + M)) v_ball_in,n
                   + ((1+e) M/(m_ball+M)) u_racket,n

Tangential racket speed and frictional/string interaction determine the available spin impulse. Partly redirecting incoming speed can produce a good volley even when the racket is not moving fast. A high, slow contact may allow downward attack with a short swing; reaching above the shoulders typically constrains the available upward/tangential path and heavy topspin. Low contact can permit a low-to-high drive, but near-floor contacts impose their own reach and swing restrictions. Do not model topspin as universally decreasing with height: the available geometry depends on stroke and profile, and strong players may generate spin from high contact.

Early implementation can use calibrated stroke-specific joint feasible envelopes `V_max(z, readiness, incoming, body, fatigue)` and `omega_max(z, readiness, incoming, body, fatigue)` with explicit time and swing-speed limits. Pace/spin intent is projected onto that envelope or realized imperfectly, not simply rewarded or punished. A bound such as `(v/V_max)^2 + (omega/omega_max)^2 <= 1` is an illustrative parameterization, not an empirical law. A measured speed-spin frontier with player/stroke-specific shape is preferable. Maintain independently configurable side-spin/backspin and natural forehand/backhand differences. Avoid assuming only a particular type of grip is optimal.

## Tests and validation before retraining

- For identical ball/contact states, reducing remaining preparation time cannot increase maximal feasible swing speed; a racket already prepared on the correct side can achieve more than a neutral or oppositely prepared racket.
- Normal reaction delay and racket movement are independently adjustable. Body locomotion may overlap takeback, but neither reaction nor swing may teleport or exceed the player's constraints.
- Check high contacts, low contacts, side reversal, stretched reaches, fast high balls, and block versus full-drive cases with and without fatigue.
- Match distributions from authorized professional ball/racket tracking or controlled player practice. Fit outgoing speed and spin jointly, for stroke family, contact height, incoming pace/angle, racket path and time available; quantify uncertainty rather than simply making 80–90 mph shots mandatory. Validate net-vs-baseline reaction and returnability.
- Compare an unchanged reward-only policy under old versus revised physics, then train afresh with new version metadata. Report contact rate, shot speed, spin, placement, point length and held-out performance. Preserve the one-million-point checkpoint as a separate scientific control.

## Diagnostic during the unchanged control run

The 409,600-point policy chose the minimum 22% pace bin on 99.7% of 256 held-out contact states. Its expected recovery depths were approximately 0.1% net (4.8 m from net), 54.1% midcourt (8 m), 44.4% baseline (10.5 m), 1.4% deep (12.2 m). These are intended recovery positions, not the current body positions. Selected long-rally visualizations are not representative of the complete sampled state distribution.

On 256 held-out snapshots with both learner-side assignments, full noise, and the same frozen 409,600-point opponent, change only the learner's pace head (all other heads and the opponent remain unchanged):

| Pace intervention | Mean learner launch speed | Point wins | Learner losses ending at net |
|---|---:|---:|---:|
| Original policy | 34.6 mph | 48.0% | 4 |
| Force 22% | 34.6 mph | 48.0% | 4 |
| Force 48% | 42.7 mph | 49.0% | 17 |
| Force 74% | 51.3 mph | 41.2% | 57 |
| Force 95% | 58.0 mph | 38.5% | 81 |

The paired win-rate differences for 74% and 95% were −6.8 pp (95% interval −10.9 to −2.9) and −9.6 pp (−13.9 to −5.3), respectively. This is a policy intervention, **not** a comparison of separately optimized high-pace policies. The pace head is independent of the intended landing, spin, and stroke heads; forcing harder shots without coordinating them can produce net errors. The simulator also restricts contact via a narrow zone and scripted receiver controller; the low return-rate may favor slow, steep shots. Do not interpret this as evidence that real players should hit softly. This motivates joint action conditioning (e.g. interpretable autoregressive categorical heads for stroke, target, pace and spin), along with a physically feasible racket-based execution model. Full results are reproducible with the pace-probe script and preserved 409,600-point checkpoint.

### Is Gaussian variance causing the net errors?

A second matched first-shot experiment used 512 synthetic contact states, the 409,600-point policy's sampled action choices, identical random keys, and only changed the pace choice and Gaussian noise scale. At 95% requested effort (about 59 mph actually launched), the net-fault counts were 69/512 at zero noise (13.5%), 66/512 at quarter noise (12.9%), 78/512 at half noise (15.2%), 113/512 at full noise (22.1%). At minimum pace the respective counts were 0, 0, 2, 7. Out faults also increased at full noise. Zero noise removes random contact misses; at any positive scale discrete Bernoulli contact failure remains separately parameterized by the implementation. Thus reducing continuous execution variance alone cannot eliminate fast-shot net collisions. Mean inverse endpoint residual was near zero; the inverse aim solver approximates the landing target, not the net-clearance constraint. It may find a ballistic arc that would hit the intended landing if the net were absent. This calls for joint pace/spin/target feasibility and realistic uncertainty. The existence of deterministic faults does not establish that the Gaussian variances are correct; estimate them from real conditional shot distributions. Full results and code: `python -m tools.probe_noise`.
