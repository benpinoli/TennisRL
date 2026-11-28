"""JIT/vmap accelerated physics using the same pure kernels as NumPy.

Inputs use the caller's floating dtype; validate finite bounds before JIT.
For float64 accuracy enable jax_enable_x64 before constructing arrays.
"""
import jax
import jax.numpy as jnp
from . import core
from .model import Atmosphere, Ball, Court, HARD, Event, Flight, Shot


@jax.jit
def flight(state, ball=Ball(), air=Atmosphere(), court=Court(), dt=1/240,
           max_steps=1440):
    initial = Flight(jnp.asarray(state), jnp.asarray(0., dtype=state.dtype),
                     jnp.int32(Event.TIMEOUT), jnp.int32(0))

    def cond(result):
        return (result.event == Event.TIMEOUT) & (result.steps < max_steps)

    def body(result):
        state, duration, event = core.step(result.state, dt, ball, air, court, jnp)
        return Flight(state, result.time + duration, event, result.steps + 1)

    return jax.lax.while_loop(cond, body, initial)


@jax.jit
def bounce(state, ball=Ball(), surface=HARD):
    return core.bounce(state, ball, surface, jnp)


@jax.jit
def shot(state, target_side, ball=Ball(), air=Atmosphere(), court=Court(),
         surface=HARD, dt=1/240, max_steps=1440, service_side=0):
    first = flight(state, ball, air, court, dt, max_steps)
    legal = (first.event == Event.GROUND) & core.in_bounds(
        first.state[:3], target_side, court, jnp, service_side)
    rebound = jax.lax.cond(legal, lambda s: bounce(s, ball, surface),
                           lambda s: s, first.state)
    second = jax.lax.cond(
        legal,
        lambda s: flight(s, ball, air, court, dt, max_steps),
        lambda s: Flight(s, jnp.asarray(0., dtype=s.dtype),
                         jnp.int32(Event.TIMEOUT), jnp.int32(0)),
        rebound)
    return Shot(first, legal, rebound, second)


@jax.jit
def batch_flight(states, ball=Ball(), air=Atmosphere(), court=Court(), dt=1/240,
                 max_steps=1440):
    """Batch independent initial states with shared physical parameters."""
    return jax.vmap(lambda s: flight(s, ball, air, court, dt, max_steps))(states)


@jax.jit
def batch_shot(states, target_sides, ball=Ball(), air=Atmosphere(), court=Court(),
               surface=HARD, dt=1/240, max_steps=1440):
    return jax.vmap(lambda s, side: shot(s, side, ball, air, court, surface,
                                       dt, max_steps))(states, target_sides)
