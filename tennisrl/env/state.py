"""Markov rally state at racket contact, independently initializable.

The immutable player profiles and world parameters are separate from the
dynamic state, but included in every transition signature. No serve or
previous point is required. Fatigue is a first-class state dimension.
"""
from enum import IntEnum
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
from tennisrl.physics import Ball, Atmosphere, Court, Surface, HARD
from tennisrl.players.movement import can_reach
from tennisrl.players.profiles import Profile
from tennisrl.players.fatigue import effective_body


class Reason(IntEnum):
    ACTIVE=0
    MISSED_CONTACT=1
    NET=2
    OUT=3
    DOUBLE_BOUNCE=4
    FLIGHT_TIMEOUT=5
    SHOT_LIMIT=6
    INVALID_CONTACT=7


class World(NamedTuple):
    ball: Ball=Ball()
    air: Atmosphere=Atmosphere()
    court: Court=Court()
    surface: Surface=HARD
    dt: float=1/120
    max_flight_time: float=6.
    max_shots: int=32
    noise_scale: float=1.
    runoff_length: float=5.
    runoff_width: float=4.


class RallyState(NamedTuple):
    ball: object                 # 9-vector at current racket contact
    positions: object            # (2,2) court coordinates
    velocities: object           # (2,2) m/s
    fatigue: object              # (2,4): legs, upper body, coordination, endurance
    readiness: object            # (2,) seconds before recovered
    pressure: object             # (2,) external score/context proxy [0,1]
    hitter: object               # index 0 on negative x / 1 on positive x
    incoming_bounces: object     # 0 volley / 1 groundstroke
    preparation_window: object  # available seconds since reaction/recovery
    elapsed: object              # in-point seconds (not match time)
    shot_count: object           # current episode decisions
    done: object
    winner: object               # -1 unresolved, 0 / 1 otherwise
    reason: object               # Reason value


class StepInfo(NamedTuple):
    launched: object
    launch: object
    sampled_target: object
    first_landing: object
    landed: object
    duration: object
    contact: object
    difficulty: object
    failure_prob: object
    inverse_residual: object
    speed_limited: object
    physics_steps: object


def stack_profiles(*profiles):
    """Turn profiles into a stacked pytree (player/pair/batch axes explicit)."""
    return jax.tree.map(lambda *values:jnp.asarray(np.stack(values)),*profiles)


def get_profile(profiles,index):
    return jax.tree.map(lambda a:a[index],profiles)


def sample_state(key, profiles, world=World(), fatigue_min=0., fatigue_max=.8):
    """Sample a physically feasible contact snapshot, not a prior rally.

    A mixed synthetic distribution covers baseline, midfield and some
    volley/approach states. This is an exploratory prior, not a real-player
    match-state distribution. The state can be edited or replaced by a
    validated tracking-derived snapshot.
    """
    k=jax.random.split(key,15)
    hitter=jax.random.randint(k[0],(),0,2,dtype=jnp.int32)
    sides=jnp.array([-1.,1.],jnp.float32)
    side=sides[hitter]
    base=jax.random.uniform(k[1],(2,),minval=7.,maxval=12.)
    net=jax.random.bernoulli(k[2],.18,(2,))
    depth=jnp.where(net,jax.random.uniform(k[3],(2,),minval=2.2,maxval=7.),base)
    positions=jnp.stack((depth*sides,jax.random.uniform(k[4],(2,),minval=-3.5,maxval=3.5)),axis=1)
    common=jax.random.uniform(k[5],(2,1),minval=fatigue_min,maxval=fatigue_max)
    f=jnp.clip(common + jax.random.normal(k[6],(2,4))*.10,fatigue_min,fatigue_max)
    max_speeds=jax.vmap(lambda player,f:effective_body(player.body,f).max_speed)(profiles,f)
    velocity=jax.random.normal(k[7],(2,2))*1.1
    norms=jnp.linalg.norm(velocity,axis=-1)
    velocity=velocity*jnp.minimum(1.,max_speeds*.5/jnp.maximum(norms,1e-8))[:,None]
    p=get_profile(profiles,hitter)
    fat=f[hitter]
    b=effective_body(p.body,fat)
    vol=net[hitter]&jax.random.bernoulli(k[8],.55)
    # Contact offsets are safely within the basic arm+racket reach envelope.
    contact_xy=positions[hitter]+jnp.array([-side*.55,
                                  jax.random.uniform(k[9],(),minval=-.70,maxval=.70)])
    contact_z=jnp.clip(b.height*jax.random.uniform(k[10],(),minval=.42,maxval=.95),
                       b.height*b.min_contact_fraction+.1,b.height*b.shoulder_height_fraction+.3)
    ball_vel=jax.random.uniform(k[11],(3,),minval=jnp.array([9.,-4.,-4.]),maxval=jnp.array([26.,4.,4.]))
    ball_vel=ball_vel.at[0].multiply(side)
    omega=jax.random.normal(k[12],(3,))*jnp.array([30.,150.,60.])
    ball=jnp.concatenate((contact_xy,jnp.reshape(contact_z,(1,)),ball_vel,omega)).astype(jnp.float32)
    readiness=jnp.zeros(2,jnp.float32)
    return RallyState(ball,positions.astype(jnp.float32),velocity.astype(jnp.float32),
                      f.astype(jnp.float32),readiness,jax.random.uniform(k[14],(2,)).astype(jnp.float32),
                      hitter,jnp.where(vol,0,1).astype(jnp.int32),
                      jax.random.uniform(k[13],(),minval=.12,maxval=.70).astype(jnp.float32),
                      jnp.float32(0),jnp.int32(0),
                      jnp.bool_(False),jnp.int32(-1),jnp.int32(Reason.ACTIVE))


def validate_state(state,profiles,world=World()):
    """Host-side validation for external snapshots; returns None or raises."""
    for name,shape in (("ball",(9,)),("positions",(2,2)),("velocities",(2,2)),
                       ("fatigue",(2,4)),("readiness",(2,)),("pressure",(2,))):
        arr=np.asarray(getattr(state,name))
        if arr.shape!=shape or not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must be finite with shape {shape}")
    if np.any((np.asarray(state.fatigue)<0)|(np.asarray(state.fatigue)>1)):
        raise ValueError("fatigue must be in [0,1]")
    if np.any((np.asarray(state.pressure)<0)|(np.asarray(state.pressure)>1)):
        raise ValueError("pressure must be in [0,1]")
    if np.any(np.asarray(state.readiness)<0) or float(state.elapsed)<0 or int(state.shot_count)<0 or float(state.preparation_window)<0:
        raise ValueError("negative time/count")
    hitter=int(state.hitter)
    if hitter not in (0,1) or int(state.incoming_bounces) not in (0,1):
        raise ValueError("Invalid hitter or incoming bounce count")
    sides=np.array([-1.,1.])
    if np.any(np.asarray(state.positions)[:,0]*sides<=0):
        raise ValueError("Players must be on their own sides")
    if not state.done:
        if state.ball[0]*sides[hitter]<=0 or state.ball[2]<world.ball.radius:
            raise ValueError("Contact ball must be above court on hitter side")
        p=get_profile(profiles,hitter)
        if not can_reach(np.asarray(state.positions[hitter]),np.asarray(state.ball[:3]),p.body,
                         np.asarray(state.fatigue[hitter])):
            raise ValueError("Contact outside hitter's current reach")
        if float(state.readiness[hitter])>1e-5:
            raise ValueError("Current hitter must be ready at a contact snapshot")


def observe(state,profiles,observer,oracle=False,world=World()):
    """Canonical per-player observation. Opponent fatigue is hidden by default.

    Noisy tracking and recurrent history can be layered over this idealized
    visible-ball/current-position observation. Include known profile
    capabilities and one's own fatigue so personalized policies are possible.
    """
    other=1-observer
    sign=1-2*observer
    p=get_profile(profiles,observer)
    scales=jnp.array([12.,5.,3.])
    sign3=jnp.array([sign,sign,1.],dtype=state.ball.dtype)
    ball=jnp.concatenate((state.ball[:3]*sign3/scales,
                          state.ball[3:6]*sign3/30.,state.ball[6:9]*sign3/400.))
    pos_scale=jnp.array([12.,5.])
    context=jnp.array([state.readiness[observer],state.readiness[other],
                       state.pressure[observer],state.pressure[other],
                       state.incoming_bounces,state.preparation_window,state.elapsed/30.,state.shot_count/32.],state.ball.dtype)
    body=jnp.array([p.body.height/2.,p.body.wingspan/2.,p.body.mass/100.,
                    p.body.max_speed/8.,p.body.acceleration/7.,p.body.braking/9.,
                    p.body.reaction_time/.3,p.body.jump_height/.5,p.handedness,
                    p.anticipation,p.balance,p.timing_precision,p.strength],state.ball.dtype)
    stroke_features=jnp.concatenate((p.strokes.max_speed/45.,p.strokes.topspin_limit/4500.,
                                      p.strokes.depth_sigma,p.strokes.lateral_sigma))
    world_features=jnp.array([world.air.density/1.225,
        world.air.wind[0]*sign/10.,world.air.wind[1]*sign/10.,world.air.wind[2]/10.,
        world.surface.restitution,world.surface.friction,world.surface.tangential_retention,
        world.ball.drag,world.ball.spin_decay],state.ball.dtype)
    other_f=jnp.where(oracle,state.fatigue[other],jnp.zeros(4,state.ball.dtype))
    return jnp.concatenate((ball,state.positions[observer]*sign/pos_scale,
                            state.positions[other]*sign/pos_scale,
                            state.velocities[observer]*sign/8.,
                            state.velocities[other]*sign/8.,
                            state.fatigue[observer],other_f,context,body,stroke_features,world_features))
