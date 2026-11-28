"""Double-precision NumPy reference solver (one trajectory at a time)."""
import numpy as np
from . import core
from .model import Atmosphere, Ball, Court, HARD, Event, Flight, Shot


def make_state(position, velocity, spin_rpm=(0., 0., 0.)):
    state = np.concatenate((np.asarray(position, float), np.asarray(velocity, float),
                            np.asarray(spin_rpm, float) * (2*np.pi/60)))
    if state.shape != (9,) or not np.all(np.isfinite(state)):
        raise ValueError("Expected three finite 3-vectors")
    return state


def flight(state, ball=Ball(), air=Atmosphere(), court=Court(), dt=1/240,
           max_steps=1440):
    state = np.asarray(state, dtype=np.float64)
    if state.shape != (9,) or not np.all(np.isfinite(state)) or state[2] < ball.radius - 1e-9:
        raise ValueError("Expected finite state (9,) on or above the surface")
    if not np.isfinite(dt) or dt <= 0 or max_steps < 1:
        raise ValueError("Expected positive timestep and step limit")
    elapsed = 0.
    for i in range(max_steps):
        state, duration, event = core.step(state, dt, ball, air, court, np)
        elapsed += duration
        if event != Event.TIMEOUT:
            return Flight(state, float(elapsed), Event(event), i + 1)
    return Flight(state, float(elapsed), Event.TIMEOUT, max_steps)


def bounce(state, ball=Ball(), surface=HARD):
    if not (0 <= surface.restitution <= 1 and surface.friction >= 0
            and 0 <= surface.tangential_retention <= 1):
        raise ValueError("Nonphysical surface parameters")
    return core.bounce(np.asarray(state, float), ball, surface, np)


def shot(state, target_side, ball=Ball(), air=Atmosphere(), court=Court(),
         surface=HARD, dt=1/240, max_steps=1440, service_side=0):
    """First flight, line call, rebound, then second flight if landing is legal."""
    if target_side not in (-1, 1) or service_side not in (-1, 0, 1):
        raise ValueError("Invalid court side")
    first = flight(state, ball, air, court, dt, max_steps)
    legal = bool(first.event == Event.GROUND and
                 core.in_bounds(first.state[:3], target_side, court, np, service_side))
    if legal:
        rebound = bounce(first.state, ball, surface)
        second = flight(rebound, ball, air, court, dt, max_steps)
    else:
        rebound = first.state.copy()
        second = Flight(first.state.copy(), 0., Event.TIMEOUT, 0)
    return Shot(first, legal, rebound, second)
