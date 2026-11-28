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
    max_speed: float = 7.
    acceleration: float = 5.
    braking: float = 7.
    reaction_time: float = 0.20
    preparation_time: float = 0.12
    lateral_speed_fraction: float = 0.85
    turn_rate: float = 8.0  # radians per second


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
