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
from tennisrl.players import functional,strike_zone,racket
from tennisrl.players.profiles import Profile
from tennisrl.players.fatigue import effective_body,effective_fatigue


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
    intercept_mode: int=2  # 0 earliest, 1 margin, 2 action flexibility
    strike_mode: int=1  # 1 narrow two-shell model; 0 historical circle audit
    racket_mode: int=1  # 1 bounded racket motion + passive impact; 0 legacy audit
    lateral_noise_model: int=1  # 0 V7 shared multiplier; 1 V8 axis-specific lateral noise
    split_step_mode: int=0  # 0 V8; 1 V9 joint; 2 pulse only; 3 onset only; 4 V10 active first stride
    shoe_traction: float=.85  # distinct from ball/court friction, provisional
    run_through_mode: int=0  # 0 V11 unpaced pursuit; 1 V12 time-synchronized running
    footwork_experiment: int=0  # 1 split impulse; 2 braking plant; 3 early settling; 4 full post-hit plant; 6 combined; 7 impulse + early settling
    contact_map_side: int=-1  # experimental active side, -1 both
    contact_map: object=None  # optional exact-profile offline witness patches
    contact_map_plan_mode: int=0  # 1 diagnostic-only mapped priority, never default
    footwork_side: int=-1  # -1 both; otherwise experimental player only
    functional_mode: object=None  # 1 functional impact with legacy shells; 2 continuous volume; 3 coupled forward/lateral reach; 4 refined quality/precision; 5 comfort-aware ranking
    functional_side: int=-1  # -1 both; -2 focal side resolved by joint collector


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
    racket_origins: object       # (2,3) local head at start of available preparation / current recovery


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
    racket_speed: object
    racket_limit: object
    racket_preparation: object
    swing_length: object
    racket_feasible: object
    racket_limited: object
    face_normal: object
    torso_yaw: object
    elbow_angle: object


def stack_profiles(*profiles):
    """Turn profiles into a stacked pytree (player/pair/batch axes explicit)."""
    return jax.tree.map(lambda *values:jnp.asarray(np.stack(values)),*profiles)


def get_profile(profiles,index):
    return jax.tree.map(lambda a:a[index],profiles)


def incoming_spin_prior(key, velocity, broad=False):
    """Synthetic contact-time mixture, not a measured post-bounce distribution."""
    group, noise=jax.random.split(key)
    u=jax.random.uniform(group)
    z=jax.random.normal(noise,(3,))
    top=jnp.where(u<.12,-1800.+650.*z[0],jnp.where(u<.22,350.+350.*z[0],2200.+(950. if broad else 650.)*z[0]))
    top=jnp.clip(top,-4000.,5200.)
    heading=velocity[:2]/jnp.maximum(jnp.linalg.norm(velocity[:2]),1e-8)
    transverse=jnp.stack((-heading[1],heading[0]))
    horizontal=heading*z[1]*350.+transverse*top
    return jnp.concatenate((horizontal,jnp.reshape(z[2]*600.,(1,))))*(2*jnp.pi/60.)


def sample_state(key, profiles, world=World(), fatigue_min=0., fatigue_max=.8, coverage=0, fatigue_override=None):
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
    if fatigue_override is not None:
        f=jnp.asarray(fatigue_override,jnp.float32)
    max_speeds=jax.vmap(lambda player,f:effective_body(player.body,f,player.fatigue,jnp).max_speed)(profiles,f)
    velocity=jax.random.normal(k[7],(2,2))*1.1
    norms=jnp.linalg.norm(velocity,axis=-1)
    velocity=velocity*jnp.minimum(1.,max_speeds*.5/jnp.maximum(norms,1e-8))[:,None]
    p=get_profile(profiles,hitter)
    fat=f[hitter]
    b=effective_body(p.body,fat,p.fatigue,jnp)
    vol=net[hitter]&jax.random.bernoulli(k[8],.55)
    # Contact offsets are safely within the basic arm+racket reach envelope.
    contact_xy=positions[hitter]+jnp.array([-side*.55,
                                  jax.random.uniform(k[9],(),minval=-.70,maxval=.70)])
    contact_z=jnp.clip(b.height*jax.random.uniform(k[10],(),minval=.42,maxval=.95),
                       b.height*b.min_contact_fraction+.1,b.height*b.shoulder_height_fraction+.3)
    ball_vel=jax.random.uniform(k[11],(3,),minval=jnp.array([9.,-4.,-4.]),maxval=jnp.array([26.,4.,4.]))
    ball_vel=ball_vel.at[0].multiply(side)
    omega=incoming_spin_prior(k[12],ball_vel)
    ball=jnp.concatenate((contact_xy,jnp.reshape(contact_z,(1,)),ball_vel,omega)).astype(jnp.float32)
    readiness=jnp.zeros(2,jnp.float32)
    standard=RallyState(ball,positions.astype(jnp.float32),velocity.astype(jnp.float32),
                      f.astype(jnp.float32),readiness,jax.random.uniform(k[14],(2,)).astype(jnp.float32),
                      hitter,jnp.where(vol,0,1).astype(jnp.int32),
                      jax.random.uniform(k[13],(),minval=.12,maxval=.70).astype(jnp.float32),
                      jnp.float32(0),jnp.int32(0),
                      jnp.bool_(False),jnp.int32(-1),jnp.int32(Reason.ACTIVE),racket.ready_pose(profiles.body,jnp))


    def broader(_):
        extra=jax.random.split(jax.random.fold_in(key,919),12)
        zones=jax.random.randint(extra[0],(2,),0,4)
        depth_min=jnp.array([1.8,4.5,8.,11.5])
        depth_max=jnp.array([4.5,8.,11.5,14.8])
        depth=depth_min[zones]+jax.random.uniform(extra[1],(2,))*(depth_max[zones]-depth_min[zones])
        pos=jnp.stack((depth*sides,jax.random.uniform(extra[2],(2,),minval=-5.8,maxval=5.8)),axis=1)
        raw_v=jax.random.normal(extra[3],(2,2))*2.2
        raw_n=jnp.linalg.norm(raw_v,axis=-1)
        vel=raw_v*jnp.minimum(1.,max_speeds*.8/jnp.maximum(raw_n,1e-8))[:,None]
        # Stratify contact heights including low slices, high bouncing balls
        # and overhead/volley situations. Derive safe horizontal offsets
        # from the actual height-dependent reach radius and fatigue.
        height_zone=jax.random.randint(extra[4],(),0,4)
        min_height=jnp.array([.19,.43,.82,1.13])[height_zone]*b.height
        max_height=jnp.array([.43,.82,1.13,1.56])[height_zone]*b.height
        z=jax.random.uniform(extra[5],(),minval=min_height,maxval=max_height)
        from tennisrl.players.movement import reach_radius
        max_z=b.height*b.shoulder_height_fraction+b.jump_height+b.wingspan/2+b.racket_reach
        z=jnp.clip(z,b.height*b.min_contact_fraction+.05,max_z-.12)
        radius=reach_radius(z,p.body,fat,jnp,p.fatigue)
        angle=jax.random.uniform(extra[6],(),minval=-jnp.pi,maxval=jnp.pi)
        offset=jnp.array([jnp.cos(angle),jnp.sin(angle)])*jax.random.uniform(extra[7],(),minval=.18,maxval=.76)*radius
        xy=pos[hitter]+offset
        xy=xy.at[0].set(side*jnp.maximum(.18,side*xy[0]))
        incoming=jax.random.uniform(extra[8],(3,),minval=jnp.array([5.,-11.,-8.]),maxval=jnp.array([32.,11.,8.]))
        incoming=incoming.at[0].multiply(side)
        spin=incoming_spin_prior(extra[9],incoming,broad=True)
        bounces=jnp.where((zones[hitter]==0)|(height_zone==3),jax.random.randint(extra[10],(),0,2),1)
        readiness=jax.random.uniform(extra[11],(2,),minval=0.,maxval=.32).at[hitter].set(0.)
        return standard._replace(ball=jnp.concatenate((xy,jnp.reshape(z,(1,)),incoming,spin)).astype(jnp.float32),
                                 positions=pos.astype(jnp.float32),velocities=vel.astype(jnp.float32),
                                 readiness=readiness.astype(jnp.float32),incoming_bounces=bounces.astype(jnp.int32))
    # Mixed training prior: plausible neutral baseline (65%), tactical
    # attack/defense (25%), broad exposed stress states (10%). This is a
    # synthetic correlated prior rather than observed match frequencies.
    mix_key=jax.random.fold_in(key,833);mk,m1,m2,m3=jax.random.split(mix_key,4)
    regime=jax.random.uniform(mk,());broad=broader(None)
    def neutral(s):
        depth=jax.random.uniform(m1,(2,),minval=9.4,maxval=12.)
        own_y=jax.random.uniform(m2,(),minval=-1.8,maxval=1.8)
        opp_y=jnp.clip(.18*own_y+jax.random.normal(m3,())*.32,-.9,.9)
        y=jnp.zeros(2).at[hitter].set(own_y).at[1-hitter].set(opp_y)
        pos=jnp.stack((depth*sides,y),axis=1)
        vel=jnp.clip(s.velocities,-1.3,1.3).at[1-hitter].set(s.velocities[1-hitter]*.25)
        ball=s.ball.at[:2].add(pos[hitter]-s.positions[hitter])
        return s._replace(ball=ball,positions=pos,velocities=vel,readiness=jnp.zeros(2),incoming_bounces=jnp.int32(1),preparation_window=jnp.maximum(s.preparation_window,.38))
    def tactical(s):
        # An approach/net or wide hitter is plausible, but the opponent's
        # position is not independently maximally exposed every point.
        pos=s.positions.at[1-hitter,1].set(jnp.clip(.3*s.positions[hitter,1]+jax.random.normal(m3,())*.8,-2.5,2.5))
        return s._replace(positions=pos)
    mixed=jax.lax.cond(regime<.65,lambda _:neutral(standard),lambda _:jax.lax.cond(regime<.90,lambda _:tactical(broad),lambda _:broad,None),None)
    sampled=jax.lax.cond(coverage==0,lambda _:standard,lambda _:jax.lax.cond(coverage==2,lambda _:broad,lambda _:mixed,None),None)
    # Direct contact snapshots must lie in a real side-specific strike shell.
    # Balance FH/BH coverage independently of the receiver's tactical preference.
    def align(s):
        kz,kh,ke=jax.random.split(jax.random.fold_in(key,712),3)
        z=jnp.clip(s.ball[2],world.ball.radius+.002,b.height+b.overhead_clearance-.025)
        offsets,widths,depth,valid=strike_zone.geometry(z,p.body,fat,p.handedness,hitter,jnp,p.fatigue,world.ball.radius)
        z=jnp.where(jnp.any(valid),z,b.height*.65)
        offsets,widths,depth,valid=strike_zone.geometry(z,p.body,fat,p.handedness,hitter,jnp,p.fatigue,world.ball.radius)
        hand=jax.random.randint(kh,(),0,2)
        hand=jnp.where(valid[hand],hand,1-hand)
        error=jax.random.uniform(ke,(2,),minval=-.3,maxval=.3)*jnp.array([depth,widths[hand]])
        xy=s.positions[hitter]+offsets[hand]+error
        return s._replace(ball=s.ball.at[:3].set(jnp.concatenate((xy,jnp.reshape(z,(1,))))))
    sampled=jax.lax.cond(world.strike_mode==1,align,lambda s:s,sampled)
    contact=racket.local_contact(sampled.positions[hitter],sampled.ball[:3],hitter,jnp)
    # Direct contact states are sampled independently but must have had
    # enough available preparation to place a compact racket at contact.
    matched,kinds=strike_zone.matching_options(sampled.positions[hitter],sampled.ball[:3],p.body,fat,p.handedness,hitter,sampled.incoming_bounces,jnp,p.fatigue,world.ball.radius)
    impairment=effective_fatigue(fat,p.fatigue,jnp)
    times=jax.vmap(lambda kind:racket.stroke_ready_time(sampled.racket_origins[hitter],contact,b,impairment,p.strokes,kind,jnp,p.handedness))(kinds)
    legacy_kind=jnp.where(sampled.incoming_bounces==0,5,jnp.where(jax.random.bernoulli(jax.random.fold_in(key,99)),0,1))
    legacy_required=racket.stroke_ready_time(sampled.racket_origins[hitter],contact,b,fat,p.strokes,legacy_kind,jnp,p.handedness)
    required=jnp.maximum(legacy_required,jnp.min(jnp.where(matched,times,1.)))
    return sampled._replace(preparation_window=jnp.where(world.racket_mode==1,jnp.maximum(sampled.preparation_window,required+.015),sampled.preparation_window))


def validate_state(state,profiles,world=World()):
    """Host-side validation for external snapshots; returns None or raises."""
    for name,shape in (("ball",(9,)),("positions",(2,2)),("velocities",(2,2)),
                       ("fatigue",(2,4)),("readiness",(2,)),("pressure",(2,)),("racket_origins",(2,3))):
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
        if world.strike_mode==1:
            valid=np.any(strike_zone.matching_options(np.asarray(state.positions[hitter]),np.asarray(state.ball[:3]),p.body,
                                         np.asarray(state.fatigue[hitter]),p.handedness,hitter,state.incoming_bounces,np,p.fatigue,world.ball.radius)[0])
        else:
            valid=can_reach(np.asarray(state.positions[hitter]),np.asarray(state.ball[:3]),p.body,
                           np.asarray(state.fatigue[hitter]),np,p.fatigue)
        if world.functional_mode is not None:
            valid=np.any(functional.matching(world,hitter,np.asarray(state.positions[hitter]),np.asarray(state.ball),p,np.asarray(state.fatigue[hitter]),state.incoming_bounces,np)[0])
        if not valid:
            raise ValueError("Contact outside hitter's current strike zone")
        if float(state.readiness[hitter])>1e-5:
            raise ValueError("Current hitter must be ready at a contact snapshot")
        if world.racket_mode==1:
            contact=racket.local_contact(np.asarray(state.positions[hitter]),np.asarray(state.ball[:3]),hitter,np)
            matched,kinds=strike_zone.matching_options(np.asarray(state.positions[hitter]),np.asarray(state.ball[:3]),p.body,np.asarray(state.fatigue[hitter]),p.handedness,hitter,state.incoming_bounces,np,p.fatigue,world.ball.radius)
            if world.functional_mode is not None:matched,kinds=functional.matching(world,hitter,np.asarray(state.positions[hitter]),np.asarray(state.ball),p,np.asarray(state.fatigue[hitter]),state.incoming_bounces,np)
            required=min([float(functional.timing(world,hitter,np.asarray(state.racket_origins[hitter]),contact,p.body,np.asarray(state.fatigue[hitter]),p.strokes,k,p.handedness,np)) for k,ok in zip(kinds,matched) if ok],default=float("inf"))
            if float(state.preparation_window)+1e-3<float(required):
                raise ValueError("Insufficient physical racket preparation for contact snapshot")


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
    racket_features=jnp.concatenate((state.racket_origins[observer]/jnp.array([1.5,1.5,3.]),
                         jnp.array([p.body.racket_max_speed/35.,p.body.racket_acceleration/360.,p.body.racket_prepare_acceleration/160.],state.ball.dtype)))
    local=racket.local_contact(state.positions[observer],state.ball[:3],observer,jnp)
    impairment=effective_fatigue(state.fatigue[observer],p.fatigue,jnp)
    kinds=jnp.arange(10,dtype=jnp.int32)
    times=jax.vmap(lambda k:functional.timing(world,observer,state.racket_origins[observer],local,p.body,impairment,p.strokes,k,p.handedness,jnp))(kinds)
    margins=state.preparation_window-times
    return jnp.concatenate((ball,state.positions[observer]*sign/pos_scale,
                            state.positions[other]*sign/pos_scale,
                            state.velocities[observer]*sign/8.,
                            state.velocities[other]*sign/8.,
                            state.fatigue[observer],other_f,context,body,stroke_features,world_features,racket_features,margins))

def next_point(key,previous_state,profiles,rest_seconds=20.,world=World(),coverage=0):
    """Carry post-point fatigue through rest into a fresh contact snapshot.

    This is a transition for multi-point training; point-only PPO currently
    does not internalize a loss of future-match capability.
    """
    from tennisrl.players.fatigue import recover_between_points
    recovered=jax.vmap(lambda f,p:recover_between_points(f,rest_seconds,p.fatigue,jnp))(previous_state.fatigue,profiles)
    return sample_state(key,profiles,world,coverage=coverage,fatigue_override=recovered)
