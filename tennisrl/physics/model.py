"""Immutable numerical parameters suitable for NumPy and JAX pytrees."""
from enum import IntEnum
from typing import NamedTuple
import math


class Ball(NamedTuple):
    mass: float = 0.057
    radius: float = 0.0335
    drag: float = 0.55
    lift_slope: float = 0.9
    lift_limit: float = 0.42
    spin_decay: float = 0.08  # inverse seconds
    inertia_ratio: float = 2 / 3  # I / (mass * radius^2), thin spherical shell


class Atmosphere(NamedTuple):
    density: float = 1.225
    wind: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gravity: float = 9.80665

    @classmethod
    def from_conditions(cls, temperature_c=15.0, altitude_m=0.0,
                        wind=(0.0, 0.0, 0.0), gravity=9.80665):
        """Dry-air approximation; use measured density when available."""
        if not -80 < temperature_c < 80 or not -500 <= altitude_m <= 10000:
            raise ValueError("Conditions outside supported approximation")
        pressure = 101325 * (1 - 2.25577e-5 * altitude_m) ** 5.25588
        return cls(pressure / (287.05 * (temperature_c + 273.15)), wind, gravity)


class Surface(NamedTuple):
    restitution: float = 0.72  # rebound normal speed / incident normal speed
    friction: float = 0.55     # Coulomb impulse limit
    tangential_retention: float = 0.85  # phenomenological deformation loss


# Illustrative presets, NOT experimentally fitted surface coefficients.
HARD = Surface(0.72, 0.55, 0.85)
CLAY = Surface(0.76, 0.65, 0.78)
GRASS = Surface(0.60, 0.35, 0.90)


class Court(NamedTuple):
    half_length: float = 23.77 / 2
    half_width: float = 8.23 / 2
    service_depth: float = 6.40
    net_half_width: float = 8.23 / 2 + 0.914
    net_center_height: float = 0.914
    net_side_height: float = 1.07
    contact_patch_radius: float = 0.0  # configurable line-call footprint


class Event(IntEnum):
    TIMEOUT = 0
    GROUND = 1
    NET = 2


class Flight(NamedTuple):
    state: object
    time: object
    event: object
    steps: object


class Shot(NamedTuple):
    first: Flight
    in_bounds: object
    rebound: object
    second: Flight
