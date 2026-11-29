"""Advance an arbitrary between-contact state to a decision boundary.

No history is reconstructed. The caller supplies sufficient dynamic
context: last hitter, bounce count, movement, fatigue, readiness,
remaining reaction delay, accumulated preparation, and recovery target.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
from .state import RallyState,Reason,World
from .rally import simulate_exchange,outcome
from tennisrl.players.racket import ready_pose


class FlightSnapshot(NamedTuple):
    ball: object
    positions: object
    velocities: object
    fatigue: object
    readiness: object
    pressure: object
    last_hitter: object
    bounces: object
    reaction_remaining: object
    preparation_credit: object
    recovery_target: object    # global (x,y) coordinates of last hitter
    elapsed: object
    racket_origins: object      # (2,3) functional racket origin / recovery pose


def make_flight_snapshot(ball,positions,velocities,fatigue,last_hitter,bounces,
                         reaction_remaining,preparation_credit,recovery_target,
                         readiness=(0.,0.),pressure=(0.,0.),elapsed=0.,world=World(),racket_origins=None):
    f=lambda a:jnp.asarray(a,jnp.float32)
    snap=FlightSnapshot(f(ball),f(positions),f(velocities),f(fatigue),
                        f(readiness),f(pressure),jnp.int32(last_hitter),jnp.int32(bounces),
                        f(reaction_remaining),f(preparation_credit),f(recovery_target),f(elapsed),
                        f([[.34,0.,1.08],[.34,0.,1.08]]) if racket_origins is None else f(racket_origins))
    validate_flight_snapshot(snap,world)
    return snap


def validate_flight_snapshot(snap,world=World()):
    for name,shape in (("ball",(9,)),("positions",(2,2)),("velocities",(2,2)),("fatigue",(2,4)),
                       ("readiness",(2,)),("pressure",(2,)),("recovery_target",(2,))):
        a=np.asarray(getattr(snap,name))
        if a.shape!=shape or not np.all(np.isfinite(a)):
            raise ValueError(f"{name} must be finite with shape {shape}")
    if int(snap.last_hitter) not in (0,1) or int(snap.bounces) not in (0,1):
        raise ValueError("invalid hitter or bounce count")
    if snap.ball[2]<world.ball.radius-1e-6:
        raise ValueError("ball cannot start below court")
    if np.any(np.asarray(snap.positions)[:,0]*np.array([-1,1])<=0):
        raise ValueError("players must stay on opposite sides")
    for name in ("fatigue","pressure"):
        a=np.asarray(getattr(snap,name))
        if np.any((a<0)|(a>1)):
            raise ValueError(f"{name} must be in [0,1]")
    if np.any(np.asarray(snap.readiness)<0) or any(float(x)<0 or not np.isfinite(float(x))
            for x in (snap.reaction_remaining,snap.preparation_credit,snap.elapsed)):
        raise ValueError("invalid preparation/reaction/recovery time")


@jax.jit
def advance_from_flight(key,snapshot,profiles,world=World()):
    """Return next contact-state (or terminal point) and flight diagnostics."""
    s=RallyState(snapshot.ball,snapshot.positions,snapshot.velocities,snapshot.fatigue,
                 snapshot.readiness,snapshot.pressure,snapshot.last_hitter,snapshot.bounces,
                 snapshot.preparation_credit,snapshot.elapsed,jnp.int32(0),jnp.bool_(False),
                 jnp.int32(-1),jnp.int32(Reason.ACTIVE),snapshot.racket_origins)
    e=simulate_exchange(snapshot.ball,s,snapshot.last_hitter,profiles,snapshot.recovery_target,
                        world,key,snapshot.bounces,snapshot.reaction_remaining,snapshot.preparation_credit)
    result=RallyState(e.ball,e.positions,e.velocities,e.fatigue,e.readiness,s.pressure,
                      jnp.where(e.contact,1-snapshot.last_hitter,snapshot.last_hitter).astype(jnp.int32),
                      e.bounces,e.preparation_window,snapshot.elapsed+e.time,jnp.int32(0),
                      e.reason!=int(Reason.ACTIVE),outcome(e.reason,e.bounces,snapshot.last_hitter),e.reason,e.racket_origins)
    return result,e
