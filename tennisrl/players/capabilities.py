"""First morphology-dependent, stationary-start reachability approximation."""
from typing import NamedTuple
import numpy as np


class Player(NamedTuple):
    height: float = 1.83
    mass: float = 78.
    wingspan: float = 1.87
    racket_reach: float = 0.55
    shoulder_height_fraction: float = 0.81
    crouch_shoulder_fraction: float = 0.45
    min_contact_fraction: float = 0.13
    jump_height: float = 0.35
    max_speed: float = 7.6
    acceleration: float = 8.
    braking: float = 9.5
    reaction_time: float = 0.20
    preparation_time: float = 0.12
    lateral_speed_fraction: float = 0.92
    turn_rate: float = 10.0  # radians per second
    shoulder_width: float = .44
    arm_asymmetry: float = .01  # relative dominant/non-dominant difference
    strike_extension: float = .82  # effective arm+racket extension
    strike_forward: float = .55  # forward contact center (m at 1.83 m)
    strike_depth_width: float = .30
    forehand_width: float = .24
    backhand_width: float = .15
    backhand_reach_factor: float = .92
    backhand_hands: int = 2
    overhead_clearance: float = .61  # two feet above head, approximate
    # Functional racket-head capacities (pro-inspired priors, not fitted).
    racket_max_speed: float = 33.0 # m/s, measured elite peak anchor
    racket_acceleration: float = 360.0 # m/s² during terminal swing
    racket_braking: float = 240.0 # m/s², follow-through deceleration
    racket_radial_acceleration: float = 1150.0 # m/s², curved distal swing constraint
    racket_prepare_speed: float = 10.0 # m/s, ready-to-takeback transfer
    racket_prepare_acceleration: float = 160.0 # m/s²
    racket_effective_mass: float = .16 # kg at impact point
    racket_restitution: float = .78 # normal ball/string COR
    racket_friction: float = .50 # effective string impulse ratio


def contact_envelope(player=Player()):
    """Vertical reach in meters; derived from height, wingspan, racket, jump."""
    shoulder = player.height * player.shoulder_height_fraction
    max_height = shoulder + player.wingspan / 2 + player.racket_reach + player.jump_height
    return player.height * player.min_contact_fraction, max_height


def reachable_distance(time, player=Player(), xp=np):
    """Stationary-start sprint distance after reaction/preparation delay."""
    t = xp.maximum(0., time - player.reaction_time - player.preparation_time)
    to_max = player.max_speed / player.acceleration
    ramp = xp.minimum(t, to_max)
    return 0.5 * player.acceleration * ramp**2 + player.max_speed * xp.maximum(0., t - to_max)


def contact_possible(player_xy, ball_xyz, time, player, xp):
    """Array-compatible reach kernel; no Python branching."""
    minimum, maximum = contact_envelope(player)
    shoulder = player.height * player.shoulder_height_fraction
    center_z = xp.clip(ball_xyz[2], player.height * player.crouch_shoulder_fraction,
                       shoulder + player.jump_height)
    vertical = xp.abs(ball_xyz[2] - center_z)
    radius = player.wingspan / 2 + player.racket_reach
    horizontal = xp.sqrt(xp.maximum(0., radius**2 - vertical**2))
    distance = xp.linalg.norm(xp.asarray(ball_xyz[:2]) - xp.asarray(player_xy))
    return ((ball_xyz[2] >= minimum) & (ball_xyz[2] <= maximum)
            & (vertical <= radius)
            & (distance <= reachable_distance(time, player, xp) + horizontal))


def can_contact(player_xy, ball_xyz, time, player=Player()):
    """Approximate feasible contact with coupled horizontal/vertical reach."""
    return bool(contact_possible(player_xy, ball_xyz, time, player, np))
