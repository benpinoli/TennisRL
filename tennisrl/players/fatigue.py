"""Bounded multidimensional fatigue dynamics, NumPy/JAX-compatible.

A fatigued point can be initialized directly without knowing match history.
The four values are normalized latent workload states, not clinical measures.
"""
import numpy as np


def evolve(fatigue, effort, dt, params, xp=np):
    """Exact constant-workload update of df/dt = a(1-f) - b f.

    effort can be scalar or a four-vector, independently controlling each
    system. Recovery continues at low workload, and slows under effort.
    """
    f = xp.asarray(fatigue)
    e = xp.clip(xp.asarray(effort),0.,1.)
    a = xp.asarray(params.accumulation)*e
    b = xp.asarray(params.recovery)*(1-e)
    rate = a+b
    equilibrium = a/xp.maximum(rate,1e-12)
    updated = equilibrium+(f-equilibrium)*xp.exp(-rate*xp.maximum(dt,0.))
    return xp.clip(xp.where((rate>0)&(dt>0),updated,f),0.,1.)


def stroke_load(fatigue, workload, params, xp=np):
    """Discrete saturating workload impulse after one attempted stroke."""
    f = xp.asarray(fatigue)
    return xp.clip(1-(1-f)*xp.exp(-xp.asarray(params.stroke_impulse)*xp.maximum(workload,0.)),0.,1.)


def effective_fatigue(fatigue, params=None, xp=np):
    if params is None:
        return fatigue
    f=xp.asarray(fatigue)
    threshold=xp.asarray(params.response_threshold)
    return xp.clip(xp.maximum(0.,f-threshold)/xp.maximum(1-threshold,.01)*
                   xp.asarray(params.response_sensitivity),0.,1.)


def effective_body(body, fatigue, params=None, xp=np):
    """Functional movement envelope; no instantaneous velocity clamping."""
    legs, upper, coordination, endurance = effective_fatigue(fatigue,params,xp)
    return body._replace(
        max_speed=body.max_speed*(1-.15*legs-.07*endurance),
        acceleration=body.acceleration*(1-.28*legs-.10*endurance),
        braking=body.braking*(1-.26*legs-.10*coordination),
        jump_height=body.jump_height*(1-.5*legs),
        turn_rate=body.turn_rate*(1-.35*legs-.15*coordination),
        reaction_time=body.reaction_time*(1+.25*coordination+.30*endurance),
        preparation_time=body.preparation_time*(1+.20*upper+.25*coordination))


def execution_factors(fatigue, params=None, xp=np):
    """Return pace, spin and precision deterioration factors (>=1 uncertainty)."""
    legs, upper, coordination, endurance = effective_fatigue(fatigue,params,xp)
    return (1-.26*upper-.13*legs-.08*endurance,
            1-.32*upper-.15*coordination,
            1+.35*legs+.4*upper+.8*coordination+.25*endurance)

def recover_between_points(fatigue, rest_seconds, params, xp=np):
    """Between-point rest. No serve/history reconstruction; carry fatigue."""
    return evolve(fatigue,0.,rest_seconds,params,xp)
