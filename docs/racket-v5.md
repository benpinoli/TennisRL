# Racket v5: compact returns and constrained impact

This experiment uses a fresh interpretable conditional multinomial policy, terminal point-winning reward only, and 1,563 updates of 128 independent points (200,064 total). It does not simulate serves or reconstruct earlier score history. Four fatigue coordinates remain part of each initial state and change with workload inside each point. All existing v3 and v4 weights are retained separately.

## Bounce audit

The v4 seed-1467 exposed-opponent trajectory had signed topspin 297.8 → 1882.8 RPM. At the same collision the horizontal speed fell approximately 12.0 → 7.4 m/s and translational plus rotational kinetic energy fell 5.385 → 2.879 J (46.5%). Friction reduces the slip velocity at the contact patch, so a ball can acquire topspin while losing energy. The viewer now displays these three changes together. This is not energy creation; bounce coefficients still require measured-court validation. See [Cross, Tennis Physics Anyone?](https://physicstoday.aip.org/quick-study/tennis-physics-anyone) and [Grip-slip behavior of a bouncing ball](https://www.physics.usyd.edu.au/~cross/PUBLICATIONS/GripSlip.pdf).

## Stroke mechanics

The extra setup durations (seconds, **in addition to mental reaction, racket transfer and swing**): forehand .085, backhand .100, slice .018, drop .015, lob .085, volley 0, half-volley .010, overhead .220, defensive flick 0, runaround .120. Compact strokes have less swing and recoil/recovery, with faster racket transfer. Full overhead has a longer swing and setup; a high volley need not use the overhead motor pattern. Slice and volley use longer one-handed extension, and elbow adjustment allows intermediate reaches without allowing central or rear contact. Strike shells retain height, wingspan, shoulder width, hand asymmetry and fatigue. The previously unreturned seed-1467 v4 launch can now be intercepted after 0.722 s with unchanged initial receiver state and shot physics.

The impact solver limits racket-face yaw and pitch and rates of changing them, and tests a simplified shoulder/elbow inverse-kinematic envelope for the chosen contact and face. The inferred yaw and elbow angle are reported in replays. This is not a fully articulated human. A later version should carry actual joint angle and velocity state, torso orientation and wrist/grip pose continuously, exert bounded coupled joint torques, and solve pre-contact movement/impact with forward kinematics and calibrated swing data. A high-speed volley cannot be assumed equivalent to a powerful overhead. Relevant measurements: [volley movement](https://pubmed.ncbi.nlm.nih.gov/10378913/), [racket movement in standard and drop volleys](https://pmc.ncbi.nlm.nih.gov/articles/PMC8439447/), [reaction and response](https://pubmed.ncbi.nlm.nih.gov/12801215/). Timing and geometry are provisional synthetic parameters, not measured individual professionals.

## Initial states

Mixed training prior: 65% correlated neutral baseline states, 25% tactical states, 10% broader stress states. This preserves independent state sampling (including fatigue and opponent position) while avoiding an overwhelming frequency of stranded receivers. Evaluation reports standard, mixed and broad stress distributions separately. No explicit incentive to hit away from an opponent, play faster or lengthen rallies has been introduced.
