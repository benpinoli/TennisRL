"""JAX event-driven rally transition between independently sampled contacts."""
from typing import NamedTuple
from functools import partial
import jax
import jax.numpy as jnp
from tennisrl.physics import core,Event
from tennisrl.players.fatigue import effective_body,effective_fatigue,evolve,stroke_load
from tennisrl.players.movement import advance,reach_radius,can_reach,movement_effort
from tennisrl.players import strike_zone,racket,split_step,contact_map,functional
from tennisrl.players.profiles import Stroke
from .state import RallyState, StepInfo, Reason, World, get_profile
from .action import execute,preferred_stroke


class Forecast(NamedTuple):
    ball: object
    time: object
    bounces: object
    found: object
    ended: object
    target: object
    planned_time: object
    best_score: object
    hand: object  # 0 forehand / 1 backhand
    steps: object
    mapped_stance_possible: object
    mapped_ready_possible: object
    mapped_timed_possible: object


class Exchange(NamedTuple):
    ball: object
    positions: object
    velocities: object
    fatigue: object
    readiness: object
    time: object
    preparation_window: object
    bounces: object
    contact: object
    reason: object
    landing: object
    landed: object
    steps: object
    racket_origins: object


def _terminal_event(ball,event,bounces,receiver_side,world):
    ground=(event==int(Event.GROUND))
    first=ground&(bounces==0)
    legal=core.in_bounds(ball[:3],receiver_side,world.court,jnp)
    reason=jnp.where(event==int(Event.NET),int(Reason.NET),int(Reason.ACTIVE))
    reason=jnp.where(first&(~legal),int(Reason.OUT),reason)
    reason=jnp.where(ground&(bounces>0),int(Reason.DOUBLE_BOUNCE),reason)
    bounced=first&legal
    return reason.astype(jnp.int32),bounced


def _travel_distance(time, projected_speed, body):
    # A conservative 1D projected reach estimate accounting for reverse
    # momentum and acceleration. Actual 2D dynamics are simulated separately.
    stop_t=jnp.maximum(0.,-projected_speed)/body.braking
    reverse_distance=jnp.minimum(0.,projected_speed)*jnp.minimum(time,stop_t)+.5*body.braking*jnp.minimum(time,stop_t)**2
    t=jnp.maximum(0.,time-stop_t)
    v0=jnp.clip(projected_speed,0.,body.max_speed)
    ramp=jnp.minimum(t,jnp.maximum(0.,body.max_speed-v0)/body.acceleration)
    return reverse_distance+v0*ramp+.5*body.acceleration*ramp**2+body.max_speed*jnp.maximum(0.,t-ramp)


def _stopping_travel(time, projected_speed, body):
    """Conservative distance to a controllable intercept, including braking."""
    a=body.acceleration;b=body.braking;vmax=body.max_speed
    reverse_t=jnp.minimum(time,jnp.maximum(0.,-projected_speed)/b)
    reverse=projected_speed*reverse_t+.5*b*reverse_t**2
    t=jnp.maximum(0.,time-reverse_t)
    v0=jnp.clip(projected_speed,0.,vmax)
    # Accelerate to peak, optionally cruise, then brake before contact.
    peak=jnp.clip((t+v0/a)/(1/a+1/b),v0,vmax)
    ramp=(peak-v0)/a;stop=peak/b
    cruise=jnp.maximum(0.,t-ramp-stop)
    distance=.5*(peak+v0)*ramp+peak*cruise+.5*peak*stop
    short=v0*t-.5*b*t*t
    return reverse+jnp.maximum(0.,jnp.where(t< v0/b,short,distance))


def _receiver_window(receiver_profile, fatigue, readiness, reaction_remaining=-1.):
    body=effective_body(receiver_profile.body,fatigue,receiver_profile.fatigue,jnp)
    reaction=body.reaction_time*(1-receiver_profile.anticipation)
    reaction=jnp.where(reaction_remaining>=0,reaction_remaining,reaction)
    # Use stroke-specific preparation for the ordinarily appropriate stroke.
    # Position is supplied by the forecast/actual contact caller; here base
    # preparation sets a lower bound before selecting stroke at contact.
    wait=jnp.maximum(reaction,readiness)
    return body,wait,body.preparation_time


def _bound(position,velocity,side,world):
    lo=jnp.array([.12,-world.court.half_width-world.runoff_width])
    hi=jnp.array([world.court.half_length+world.runoff_length,
                  world.court.half_width+world.runoff_width])
    local=position*jnp.array([side,1.])
    constrained=jnp.clip(local,lo,hi)*jnp.array([side,1.])
    return constrained,jnp.where(jnp.abs(constrained-position)>1e-6,0.,velocity)


def _body_target(ball_xy,player_xy,radius,side,world):
    delta=player_xy-ball_xy
    dist=jnp.linalg.norm(delta)
    direction=jnp.where(dist>1e-6,delta/jnp.maximum(dist,1e-6),jnp.array([side,0.]))
    target=ball_xy+direction*jnp.minimum(.75,jnp.maximum(0.,radius)*.6)
    return _bound(target,jnp.zeros(2,ball_xy.dtype),side,world)[0]


def forecast_intercept(launch,state,receiver,profile,world,initial_bounces=0,reaction_remaining=-1.,preparation_credit=0.,intent=0,diagnose=False):
    """Predict legal intercept windows from the observable outgoing trajectory.

    This is a deterministic physics forecast, not a future opponent oracle.
    A following step adds perception error and simulates actual momentum.
    """
    # Intent 0 exactly preserves V10; 1..18 choose timing, hand and stop/run.
    mode=jnp.maximum(0,intent-1)
    timing_choice=mode//6
    hand_choice=(mode//2)%3
    running=(intent>0)&(mode%2==1)
    side=2*receiver-1
    cmap=contact_map.for_player(world,receiver,jnp)
    pos,vel=state.positions[receiver],state.velocities[receiver]
    fatigue=state.fatigue[receiver]
    impairment=effective_fatigue(fatigue,profile.fatigue,jnp)
    body,wait,prep=_receiver_window(profile,fatigue,state.readiness[receiver],reaction_remaining)
    reaction=body.reaction_time*(1-profile.anticipation)
    reaction=jnp.where(reaction_remaining>=0,reaction_remaining,reaction)
    motor_wait=split_step.motor_wait(reaction,state.readiness[receiver],world.split_step_mode,jnp)
    pulse_enabled=(world.split_step_mode==1)|(world.split_step_mode==2)|(world.split_step_mode==4)
    peak=split_step.shared_peak(body.mass,impairment,jnp)
    traction_g=jnp.where(pulse_enabled,world.shoe_traction*world.air.gravity,jnp.inf)
    impulse_mode=((world.footwork_experiment==1)|(world.footwork_experiment==6)|(world.footwork_experiment==7))&((world.footwork_side<0)|(world.footwork_side==receiver))
    impulse=split_step.extra_drive_impulse(body,peak,traction_g,motor_wait,jnp)
    origin=racket.recover(state.racket_origins[receiver],body,impairment,jnp.maximum(0.,wait-state.readiness[receiver]),jnp)
    dt=jnp.where(world.strike_mode==1,jnp.minimum(world.dt,1/120),world.dt*2)
    initial=Forecast(launch,jnp.float32(0),jnp.int32(initial_bounces),jnp.bool_(False),
                     jnp.bool_(False),pos,jnp.float32(0),jnp.float32(-1e9),jnp.int32(0),jnp.int32(0),jnp.bool_(False),jnp.bool_(False),jnp.bool_(False))

    def cond(f):
        return ((~f.found)|(world.intercept_mode!=0))&(~f.ended)&(f.time<world.max_flight_time)&(f.steps<2000)

    def update(f):
        ball,duration,event=core.step(f.ball,dt,world.ball,world.air,world.court,jnp)
        reason,bounced=_terminal_event(ball,event,f.bounces,side,world)
        t=f.time+duration
        bounces=f.bounces+bounced.astype(jnp.int32)
        ball=jax.lax.cond(bounced,lambda b:core.bounce(b,world.ball,world.surface,jnp),lambda b:b,ball)
        reach=reach_radius(ball[2],profile.body,fatigue,jnp,profile.fatigue)
        drift=pos+vel*jnp.minimum(t,motor_wait)
        fraction,normal_excess=split_step.mean_drive(motor_wait,t,world.split_step_mode,jnp)
        ac,br=split_step.force_limits(body,peak,fraction,traction_g,jnp,normal_excess)
        ac=jnp.where(impulse_mode,body.acceleration,ac);br=jnp.where(impulse_mode,body.braking,br)
        travel_body=body._replace(acceleration=ac,braking=br)
        move_time=jnp.maximum(0.,t-motor_wait)
        delta=ball[:2]-drift
        dist=jnp.linalg.norm(delta)
        direction=delta/jnp.maximum(dist,1e-6)
        projected=jnp.dot(vel,direction)
        boosted=split_step.directed_impulse(vel,direction,impulse,body.max_speed,jnp)
        projected=jnp.where(impulse_mode&(t>=motor_wait),jnp.dot(boosted,direction),projected)
        travel=_travel_distance(move_time,projected,travel_body)
        target=_body_target(ball[:2],drift,reach,side,world)
        kind=preferred_stroke(receiver,profile,ball,target,bounces)
        preparation=jnp.maximum(prep,profile.strokes.preparation[kind]*(1+.3*impairment[1]+.3*impairment[2]))
        valid=(reason==int(Reason.ACTIVE))&(ball[0]*side>0)&(reach>=0)&(t>=wait+jnp.maximum(0.,preparation-preparation_credit))
        margin=jnp.maximum(0.,travel)+reach*.80-dist
        # An earliest intercept has no timing margin. Prefer a comfortable
        # feasible window after accounting for turn/brake limits and height.
        # Delay is a small tie-breaker, not a reward or tactical objective.
        turn_penalty=.20*jnp.maximum(0.,jnp.linalg.norm(vel)-projected)
        height_quality=1-jnp.minimum(1.,jnp.abs(ball[2]/body.height-profile.strokes.preferred_height[kind]))
        score=jnp.minimum(margin-turn_penalty,2.)+.25*height_quality-.30*t
        eligible=valid&(margin>=0)

        # For the narrow contact model, plan BOTH candidate body positions
        # rather than a radius around the ball. A forehand bonus can make a
        # runaround attractive, but never makes an unreachable target legal.
        def narrow(_):
            offsets,widths,depth,height_ok,kinds=strike_zone.options(ball[2],profile.body,fatigue,
                profile.handedness,receiver,bounces,jnp,profile.fatigue,world.ball.radius,cmap)
            if world.functional_mode is not None:
                offsets,widths,depth,height_ok,kinds=functional.options(world,receiver,ball[2],profile,fatigue,bounces,jnp)
            targets=ball[:2]-offsets
            bounded=jax.vmap(lambda p:_bound(p,jnp.zeros(2,ball.dtype),side,world)[0])(targets)
            delta=bounded-drift
            dist=jnp.linalg.norm(delta,axis=1)
            direction=delta/jnp.maximum(dist[:,None],1e-6)
            projected=direction@vel
            boosted=jax.vmap(lambda d:split_step.directed_impulse(vel,d,impulse,body.max_speed,jnp))(direction)
            projected=jnp.where(impulse_mode&(t>=motor_wait),jnp.sum(boosted*direction,axis=1),projected)
            anisotropy=jnp.sqrt(direction[:,0]**2+(body.lateral_speed_fraction*direction[:,1])**2)
            anisotropy=jnp.where(dist<1e-5,1.,anisotropy)
            available=jnp.maximum(0.,t-wait)
            travel=jax.vmap(lambda v,scale:jax.lax.cond((world.racket_mode==1)&(~running),lambda _: _stopping_travel(move_time,v,travel_body._replace(max_speed=body.max_speed*scale)),lambda _: _travel_distance(move_time,v,travel_body._replace(max_speed=body.max_speed*scale)),operand=None))(projected,anisotropy)
            required=jnp.maximum(prep,profile.strokes.preparation[kinds]*(1+.3*impairment[1]+.3*impairment[2]))
            local=jax.vmap(lambda p:racket.local_contact(p,ball[:3],receiver,jnp))(bounded)
            compact=jax.vmap(lambda c,k:functional.timing(world,receiver,origin,c,body,impairment,profile.strokes,k,profile.handedness,jnp))(local,kinds)
            compact=contact_map.ready_vector(compact,cmap,profile.body,profile.handedness,origin,impairment,jnp)
            required=jnp.where(world.racket_mode==1,compact,required)
            slack=travel-dist+.5*jnp.minimum(widths,depth)-.10*jnp.maximum(0.,jnp.linalg.norm(vel)-projected)
            clipped=jnp.linalg.norm(targets-bounded,axis=1)>.02
            stance_possible=height_ok&(~clipped)&(ball[0]*side>0)&(reason==int(Reason.ACTIVE))&(slack>=0)
            feasible=stance_possible&(t>=wait+jnp.maximum(0.,required-preparation_credit))
            quality=1-jnp.minimum(1.,jnp.abs(ball[2]/body.height-profile.strokes.preferred_height[kinds]))
            # Preference is calibrated in equivalent metres of margin. Skill
            # advantage is already represented by the stroke-specific table.
            bonus=jnp.tile(jnp.array([profile.forehand_preference*.45,0.]),4)
            if cmap is not None:bonus=jnp.concatenate((bonus,jnp.zeros(kinds.shape[0]-8)))
            if world.functional_mode is not None:
                bonus=jnp.concatenate((bonus,bonus[:8]))
                fq=jax.vmap(lambda c,k:functional.quality(c,body,profile.strokes,k,profile.handedness,jnp,world.functional_mode>=4))(local,kinds)
                quality=jnp.where(functional.enabled(world,receiver,jnp),.5*quality+.5*fq,quality)
            scores=jnp.minimum(slack,1.6)+.28*quality+bonus-.22*t
            if world.functional_mode is not None:
                # E39: excess reach margin is not a reason to accept a weak
                # contact when a sufficiently safe comfortable stance exists.
                # One fixed, preregistered ranking ablation, no reward change.
                prefer=functional.enabled(world,receiver,jnp)&(world.functional_mode>=5)
                comfortable=jnp.minimum(slack,.60)+.28*quality+1.0*(fq-1.)+bonus-.22*t
                scores=jnp.where(prefer,comfortable,scores)
            def flexibility(_):
                # At each feasible stance count distinct ready families, not
                # candidate hand positions. This preserves tactical options
                # without preferring any particular stroke or reward.
                def at_stance(pos,c):
                    matched,options=strike_zone.matching_options(pos,ball[:3],profile.body,fatigue,
                        profile.handedness,receiver,bounces,jnp,profile.fatigue,world.ball.radius,cmap)
                    if world.functional_mode is not None:matched,options=functional.matching(world,receiver,pos,ball,profile,fatigue,bounces,jnp)
                    times=jax.vmap(lambda k:functional.timing(world,receiver,origin,c,body,impairment,profile.strokes,k,profile.handedness,jnp))(options)
                    times=contact_map.ready_vector(times,cmap,profile.body,profile.handedness,origin,impairment,jnp)
                    ready=matched&(times<=available+preparation_credit+1e-6)
                    return jnp.sum(jnp.stack((jnp.any(ready&((options==0)|(options==1))),jnp.any(ready&(options==2)),jnp.any(ready&(options==5)),jnp.any(ready&(options==7)))))
                count=jax.vmap(at_stance)(bounded,local)
                return .40*jnp.maximum(count-1,0)
            scores=scores+jax.lax.cond(world.intercept_mode==2,flexibility,lambda _:jnp.zeros_like(scores),None)
            # Choose a feasible ball/stance window rather than changing reward.
            # Early and late modes bias time and forward/backward court depth.
            time_bias=jnp.array([-2.5,0.,1.4])[timing_choice]*t
            depth_bias=jnp.array([.20,0.,-.20])[timing_choice]*side*(pos[0]-bounded[:,0])
            hand_index=jnp.arange(kinds.shape[0])%2
            if cmap is not None:hand_index=hand_index.at[8:].set(0)
            hand_bonus=1.2*((hand_choice>0)&(hand_index==(hand_choice-1)))
            scores=scores+jnp.where(intent>0,time_bias+depth_bias+hand_bonus,0.)
            if cmap is not None:
                # Diagnostic counterfactual only: choose a feasible mapped
                # contact if any exists. Never relax physics or reward winning
                # differently. Default mode keeps the original ranking.
                scores=scores+jnp.where((world.contact_map_plan_mode==1)&(jnp.arange(kinds.shape[0])>=8),100.,0.)
            select=jnp.argmax(jnp.where(feasible,scores,-1e9))
            fallback=jnp.argmin(jnp.where((jnp.arange(kinds.shape[0])<8)|height_ok,dist,jnp.inf))
            selected=jnp.where(jnp.any(feasible),select,fallback)
            if diagnose and cmap is not None:
                geom=jnp.any(stance_possible[8:]);ready=jnp.any(stance_possible[8:]&jnp.isfinite(required[8:]));timed=jnp.any(feasible[8:])
            else:geom=ready=timed=jnp.bool_(False)
            return bounded[selected],scores[selected],jnp.any(feasible),selected.astype(jnp.int32),geom,ready,timed
        target,score,eligible,hand,geom,ready,timed=jax.lax.cond(world.strike_mode==1,narrow,
            lambda _:(target,score,eligible,jnp.int32(0),jnp.bool_(False),jnp.bool_(False),jnp.bool_(False)),operand=None)
        better=eligible&((~f.found)|(score>f.best_score))
        select=jnp.where(world.intercept_mode==0,eligible,better)
        fallback=(~f.found)&(~select)
        planned=jnp.where(select,t,jnp.where(fallback,t,f.planned_time))
        chosen=jnp.where(select|fallback,target,f.target)
        return Forecast(ball,t,bounces,f.found|eligible,reason!=int(Reason.ACTIVE),
                        chosen,planned,jnp.where(select,score,f.best_score),jnp.where(select|fallback,hand,f.hand),f.steps+1,f.mapped_stance_possible|geom,f.mapped_ready_possible|ready,f.mapped_timed_possible|timed)
    return jax.lax.while_loop(cond,update,initial)


def simulate_exchange(launch,state,hitter,profiles,recovery_target,world,key,
                      initial_bounces=0,reaction_remaining=-1.,preparation_credit=0.,record=False,intent=0):
    receiver=1-hitter
    side=2*receiver-1
    rp=get_profile(profiles,receiver)
    cmap=contact_map.for_player(world,receiver,jnp)
    hp=get_profile(profiles,hitter)
    forecast=forecast_intercept(launch,state,receiver,rp,world,initial_bounces,reaction_remaining,preparation_credit,intent)
    uncertainty=rp.trajectory_sigma*(1+hp.deception)*(1+.35*effective_fatigue(state.fatigue[receiver],rp.fatigue,jnp)[2])
    prediction_noise=jax.random.normal(key,(2,),dtype=launch.dtype)*uncertainty*world.noise_scale
    target=forecast.target+prediction_noise
    target,_=_bound(target,jnp.zeros(2,launch.dtype),side,world)
    recovery_target,_=_bound(recovery_target,jnp.zeros(2,launch.dtype),-side,world)
    rb,reaction_wait,base_prep=_receiver_window(rp,state.fatigue[receiver],state.readiness[receiver],reaction_remaining)
    ri=effective_fatigue(state.fatigue[receiver],rp.fatigue,jnp)
    reaction=rb.reaction_time*(1-rp.anticipation)
    reaction=jnp.where(reaction_remaining>=0,reaction_remaining,reaction)
    motor_wait=split_step.motor_wait(reaction,state.readiness[receiver],world.split_step_mode,jnp)
    pulse_enabled=(world.split_step_mode==1)|(world.split_step_mode==2)|(world.split_step_mode==4)
    peak=split_step.shared_peak(rb.mass,ri,jnp)
    traction_g=jnp.where(pulse_enabled,world.shoe_traction*world.air.gravity,jnp.inf)
    receiver_exp=(world.footwork_side<0)|(world.footwork_side==receiver)
    hitter_exp=(world.footwork_side<0)|(world.footwork_side==hitter)
    impulse_mode=((world.footwork_experiment==1)|(world.footwork_experiment==6)|(world.footwork_experiment==7))&receiver_exp
    brake_r=((world.footwork_experiment==2)|(world.footwork_experiment==6))&receiver_exp
    brake_h=((world.footwork_experiment==2)|(world.footwork_experiment==4)|(world.footwork_experiment==6))&hitter_exp
    full_plant=((world.footwork_experiment==4)|(world.footwork_experiment==6))&hitter_exp
    impulse=split_step.extra_drive_impulse(rb,peak,traction_g,motor_wait,jnp)
    hb=effective_body(hp.body,state.fatigue[hitter],hp.fatigue,jnp)
    hi=effective_fatigue(state.fatigue[hitter],hp.fatigue,jnp)
    hpeak=split_step.shared_peak(hb.mass,hi,jnp)
    rbrake,rjump=split_step.braking_plant(rb,peak,world.shoe_traction*world.air.gravity,jnp)
    hbrake,hjump=split_step.braking_plant(hb,hpeak,world.shoe_traction*world.air.gravity,jnp)
    planned_running=(intent>0)&((jnp.maximum(0,intent-1)%2)==1)
    # Same planned contact target, with a conservative rest-to-rest slack
    # test for early settling; no new score/reward or future information.
    initial_v=state.velocities[receiver]
    drift=state.positions[receiver]+initial_v*motor_wait
    offset=target-drift;dist=jnp.linalg.norm(offset)
    direction=offset/jnp.maximum(dist,1e-8)
    projected=jnp.dot(initial_v,direction)
    axis=rb.max_speed*jnp.sqrt(direction[0]**2+(rb.lateral_speed_fraction*direction[1])**2)
    turn_delay=jnp.maximum(0.,jnp.linalg.norm(initial_v)-projected)/jnp.maximum(rb.braking,1e-5)
    time_for_settle=jnp.maximum(0.,forecast.planned_time-motor_wait-split_step.SETTLE_BUFFER_S-turn_delay)
    stop_reach=_stopping_travel(time_for_settle,projected,rb._replace(max_speed=jnp.maximum(axis,.1)))
    early_settle=((world.footwork_experiment==3)|(world.footwork_experiment==6)|(world.footwork_experiment==7))&receiver_exp&planned_running&forecast.found&(time_for_settle>0)&(dist<=stop_reach)&(dist>=jnp.maximum(projected,0.)**2/(2*rb.braking)-.04)
    receiver_origin=racket.recover(state.racket_origins[receiver],rb,ri,jnp.maximum(0.,reaction_wait-state.readiness[receiver]),jnp)
    initial=Exchange(launch,state.positions,state.velocities,state.fatigue,state.readiness,
                     jnp.float32(0),jnp.float32(preparation_credit),jnp.int32(initial_bounces),jnp.bool_(False),jnp.int32(Reason.ACTIVE),
                     jnp.zeros(3,launch.dtype),jnp.bool_(False),jnp.int32(0),state.racket_origins)

    def cond(e):
        return (~e.contact)&(e.reason==int(Reason.ACTIVE))&(e.time<world.max_flight_time)&(e.steps<2400)

    def update(e):
        # Narrow windows need finer integration to avoid skipping an entire
        # strike band at high incoming speed.
        dt=jnp.where(world.strike_mode==1,jnp.minimum(world.dt,1/360),world.dt)
        ball,duration,event=core.step(e.ball,dt,world.ball,world.air,world.court,jnp)
        reason,bounced=_terminal_event(ball,event,e.bounces,side,world)
        t=e.time+duration
        bounces=e.bounces+bounced.astype(jnp.int32)
        landed=(event==int(Event.GROUND))&(e.bounces==0)
        landing=jnp.where(landed,ball[:3],e.landing)
        ball=jax.lax.cond(bounced,lambda b:core.bounce(b,world.ball,world.surface,jnp),lambda b:b,ball)
        # Before new visual information is processed, coast on existing
        # momentum; a recovering player instead brakes.
        rpos,rvel=e.positions[receiver],e.velocities[receiver]
        hpos,hvel=e.positions[hitter],e.velocities[hitter]
        follow=ball[:2]+ball[3:5]*.12
        follow,_=_bound(follow,jnp.zeros(2,launch.dtype),side,world)
        rtarget=jnp.where(e.time>forecast.planned_time+.10,follow,target)
        def narrow_target(_):
            # Repeated observations refine the initial noisy intercept.
            # Close to the planned moment, position accurately at the
            # chosen hitting side, not directly on the ball trajectory.
            remaining=forecast.planned_time-e.time
            frac=jnp.clip(remaining/.45,.12,1.)
            nominal=forecast.target+prediction_noise*frac
            predicted=ball.at[:2].add(ball[3:5]*.045)
            offsets,_,_,eligible,_=strike_zone.options(ball[2],rp.body,e.fatigue[receiver],
                rp.handedness,receiver,bounces,jnp,rp.fatigue,world.ball.radius,cmap)
            if world.functional_mode is not None:offsets,_,_,eligible,_=functional.options(world,receiver,ball[2],rp,e.fatigue[receiver],bounces,jnp)
            follow=predicted[:2]-offsets[forecast.hand]
            # After the chosen window, attempt a later interception on the
            # nearest feasible side if still alive.
            nearest=jnp.argmin(jnp.where(eligible,jnp.linalg.norm(ball[:2]-offsets-rpos,axis=1),1e6))
            follow_late=predicted[:2]-offsets[nearest]
            follow=jnp.where((remaining<-.12)|(~eligible[forecast.hand]),follow_late,follow)
            return jnp.where(remaining<-.045,follow,nominal)
        rtarget=jax.lax.cond(world.strike_mode==1,narrow_target,lambda _:rtarget,operand=None)
        rtarget,_=_bound(rtarget,jnp.zeros(2,ball.dtype),side,world)
        rtarget=jnp.where(e.time<motor_wait,rpos+rvel*5.,rtarget)
        rtarget=jnp.where(e.readiness[receiver]>0,rpos,rtarget)
        htarget=jnp.where(e.readiness[hitter]>0,hpos,recovery_target)
        fraction,normal_excess=split_step.mean_drive(e.time,t,world.split_step_mode,jnp)
        traction=traction_g*(1+normal_excess)
        running=(intent>0)&((jnp.maximum(0,intent-1)%2)==1)&(e.time<=forecast.planned_time+.05)&(e.time>=motor_wait)&(e.readiness[receiver]<=0)
        time_to_target=jnp.where(world.run_through_mode==1,jnp.maximum(0.,forecast.planned_time-e.time),-1.)
        running=running&((world.run_through_mode==0)|(e.time<forecast.planned_time))&(~early_settle)
        plant_start=jnp.maximum(motor_wait,forecast.planned_time-split_step.PLANT_S)
        # Do not spend another plant impulse during the compressed first
        # stance. A short deadline may therefore have no additional plant.
        plant_start=jnp.where(world.footwork_experiment==6,jnp.maximum(plant_start,split_step.LANDING_S+split_step.STRIDE_DURATION_S),plant_start)
        plant_available=(world.footwork_experiment!=6)|(plant_start<forecast.planned_time)
        rplant=plant_available&brake_r&((~planned_running)|early_settle)&(e.time>=plant_start)&(e.time<plant_start+split_step.PLANT_S)
        rstart=plant_available&brake_r&((~planned_running)|early_settle)&(e.time<plant_start)&(t>=plant_start)
        rdist=jnp.linalg.norm(rtarget-rpos)
        rstart=rstart&(rdist<=jnp.linalg.norm(rvel)**2/(2*jnp.maximum(rb.braking,1e-5))+.15)
        rvel=jnp.where(rstart,split_step.brake_impulse(rvel,rjump,jnp),rvel)
        hplant=brake_h&(state.readiness[hitter]>0)&(e.time<split_step.PLANT_S)
        hstart=hplant&(e.steps==0)
        hbudget=jnp.where(full_plant,hjump+hbrake*split_step.PLANT_S,hjump)
        hvel=jnp.where(hstart,split_step.brake_impulse(hvel,hbudget,jnp),hvel)
        hplant_v=hvel
        rpos,rvel,re=advance(rpos,rvel,rtarget,duration,rp.body,e.fatigue[receiver],jnp,rp.fatigue,jnp.where(rplant,0.,fraction),jnp.where(impulse_mode,0.,peak),traction,running,time_to_target,jnp.where(rplant,rbrake,jnp.inf))
        # Legacy controller accelerated in the old direction during reaction.
        # The margin controller truly coasts until new visual information can
        # affect motion; a recovering player brakes instead.
        coast=((world.intercept_mode!=0)&(e.time<motor_wait)&(e.readiness[receiver]<=0.))|(pulse_enabled&(e.time<split_step.LANDING_S))
        rpos=jnp.where(coast,e.positions[receiver]+e.velocities[receiver]*duration,rpos)
        rvel=jnp.where(coast,e.velocities[receiver],rvel)
        kick=impulse_mode&(e.time<motor_wait)&(t>=motor_wait)
        # Apply one bounded impulse at readiness crossing; do not give a
        # second continuous split boost. Preserve position continuity.
        kicked=split_step.directed_impulse(rvel,target-rpos,impulse,rb.max_speed,jnp)
        rvel=jnp.where(kick,kicked,rvel)
        re=jnp.where(coast,movement_effort(rvel,jnp.zeros(2,rvel.dtype),duration,rp.body,e.fatigue[receiver],jnp,rp.fatigue),re)
        hpos,hvel,he=advance(hpos,hvel,htarget,duration,hp.body,e.fatigue[hitter],jnp,hp.fatigue,brake_cap=jnp.where(hplant,hbrake,jnp.inf))
        # Mode 4 accounts for the *entire* finite stance in the impulse.
        # Coast on remaining momentum during that stance, without also using
        # ordinary braking or accelerating into recovery.
        hpos=jnp.where(hplant&full_plant,e.positions[hitter]+hplant_v*duration,hpos)
        hvel=jnp.where(hplant&full_plant,hplant_v,hvel)
        # Fold the extra impulse work into the following short stance;
        # use the existing capped fatigue workload, not a free boost.
        kick_work=jnp.clip(.36*(impulse/split_step.PLANT_S/jnp.maximum(rb.acceleration,.1))**2,0.,1.)
        impulse_stance=impulse_mode&(e.time>=motor_wait)&(e.time<motor_wait+split_step.PLANT_S)
        re=jnp.where(impulse_stance,jnp.maximum(re,kick_work),re)
        re=jnp.where(rplant,jnp.maximum(re,jnp.clip(.36*(rjump/split_step.PLANT_S/jnp.maximum(rb.acceleration,.1))**2,0.,1.)),re)
        he=jnp.where(hplant,jnp.maximum(he,jnp.clip((hbudget/split_step.PLANT_S/jnp.maximum(hb.acceleration,.1))**2*.36,0.,1.)),he)
        rpos,rvel=_bound(rpos,rvel,side,world)
        hpos,hvel=_bound(hpos,hvel,-side,world)
        rf=evolve(e.fatigue[receiver],re*jnp.array([1.,.15,.5,1.]),duration,rp.fatigue,jnp)
        hf=evolve(e.fatigue[hitter],he*jnp.array([1.,.15,.5,1.]),duration,hp.fatigue,jnp)
        readiness=jnp.maximum(0.,e.readiness-duration)
        kind=preferred_stroke(receiver,rp,ball,rpos,bounces)
        impairment=effective_fatigue(rf,rp.fatigue,jnp)
        prep=jnp.maximum(base_prep,rp.strokes.preparation[kind]*(1+.3*impairment[1]+.3*impairment[2]))
        local=racket.local_contact(rpos,ball[:3],receiver,jnp)
        matched,kinds=strike_zone.matching_options(rpos,ball[:3],rp.body,rf,rp.handedness,receiver,bounces,jnp,rp.fatigue,world.ball.radius,cmap)
        if world.functional_mode is not None:matched,kinds=functional.matching(world,receiver,rpos,ball,rp,rf,bounces,jnp)
        ready_times=jax.vmap(lambda k:functional.timing(world,receiver,receiver_origin,local,rp.body,impairment,rp.strokes,k,rp.handedness,jnp))(kinds)
        ready_times=contact_map.ready_vector(ready_times,cmap,rp.body,rp.handedness,receiver_origin,impairment,jnp)
        available=preparation_credit+jnp.maximum(0.,t-reaction_wait)
        prepared=matched&(ready_times<=available+1e-6)
        prep=jnp.where(world.racket_mode==1,0.,prep)
        in_zone=jnp.where(world.racket_mode==1,jnp.any(prepared),jnp.any(matched))
        reachable=jnp.where(world.strike_mode==1,in_zone,can_reach(rpos,ball[:3],rp.body,rf,jnp,rp.fatigue))
        timing=(world.racket_mode==0)|(~forecast.found)|(t>=forecast.planned_time-.05)|((intent==0)&jnp.any(prepared&(kinds==int(Stroke.VOLLEY))))
        contact=(reason==int(Reason.ACTIVE))&(ball[0]*side>0)&(t>=reaction_wait+jnp.maximum(0.,prep-preparation_credit))&(readiness[receiver]<=0)&reachable&timing
        # Carry actual ready/follow-through endpoints between strikes. The
        # receiver origin is frozen at the start of its current prep window.
        h_origin=racket.recover(state.racket_origins[hitter],hp.body,effective_fatigue(hf,hp.fatigue,jnp),jnp.maximum(0.,t-state.readiness[hitter]),jnp)
        r_origin=jnp.where(t>=reaction_wait,receiver_origin,racket.recover(state.racket_origins[receiver],rb,ri,jnp.maximum(0.,t-state.readiness[receiver]),jnp))
        rackets=e.racket_origins.at[hitter].set(h_origin).at[receiver].set(r_origin)
        return Exchange(ball,e.positions.at[receiver].set(rpos).at[hitter].set(hpos),
                        e.velocities.at[receiver].set(rvel).at[hitter].set(hvel),
                        e.fatigue.at[receiver].set(rf).at[hitter].set(hf),
                        readiness,t,preparation_credit+jnp.maximum(0.,t-reaction_wait),bounces,contact,reason,landing,e.landed|landed,e.steps+1,rackets)

    if record:
        # Recording uses exactly the same update closure; the training path
        # remains allocation-free. Index zero is the post-contact launch.
        frames=jax.tree.map(lambda x:jnp.zeros((2401,)+x.shape,x.dtype).at[0].set(x),initial)
        def record_update(carry):
            e,frames=carry
            e=update(e)
            frames=jax.tree.map(lambda buf,x:buf.at[e.steps].set(x),frames,e)
            return e,frames
        result,frames=jax.lax.while_loop(lambda carry:cond(carry[0]),record_update,(initial,frames))
    else:
        result=jax.lax.while_loop(cond,update,initial)
    timeout=(~result.contact)&(result.reason==int(Reason.ACTIVE))
    result=result._replace(reason=jnp.where(timeout,int(Reason.FLIGHT_TIMEOUT),result.reason).astype(jnp.int32))
    if record:
        frames=jax.tree.map(lambda buf,x:buf.at[result.steps].set(x),frames,result)
        return result,frames
    return result


def outcome(reason,bounces,hitter):
    receiver=1-hitter
    winner=jnp.where(reason==int(Reason.DOUBLE_BOUNCE),hitter,-1)
    winner=jnp.where((reason==int(Reason.NET))&(bounces>0),hitter,winner)
    winner=jnp.where((reason==int(Reason.OUT))|((reason==int(Reason.NET))&(bounces==0)),receiver,winner)
    return winner.astype(jnp.int32)


def _empty_info(state):
    return StepInfo(jnp.bool_(False),state.ball,jnp.zeros(2,state.ball.dtype),
                    jnp.zeros(3,state.ball.dtype),jnp.bool_(False),jnp.float32(0),
                    jnp.bool_(False),jnp.float32(0),jnp.float32(0),jnp.float32(0),
                    jnp.bool_(False),jnp.int32(0),jnp.float32(0),jnp.float32(0),jnp.float32(0),jnp.float32(0),jnp.bool_(False),jnp.bool_(False),jnp.zeros(3,state.ball.dtype),jnp.float32(0),jnp.float32(0))


def prepare_attempt(key,state,action,profiles,world):
    "Shared stochastic strike preparation for training and replay."
    hitter=state.hitter
    receiver=1-hitter
    profile=get_profile(profiles,hitter)
    k1,k2=jax.random.split(key)
    cmap=contact_map.for_player(world,hitter,jnp)
    hand=strike_zone.contact_side(state.positions[hitter],state.ball[:3],profile.body,state.fatigue[hitter],
                                  profile.handedness,hitter,jnp,profile.fatigue,world.ball.radius)
    family_hand=strike_zone.contact_side(state.positions[hitter],state.ball[:3],profile.body,state.fatigue[hitter],profile.handedness,hitter,jnp,profile.fatigue,world.ball.radius,action.stroke)
    union,_=strike_zone.matching_options(state.positions[hitter],state.ball[:3],profile.body,state.fatigue[hitter],profile.handedness,hitter,state.incoming_bounces,jnp,profile.fatigue,world.ball.radius)
    functional_active=None
    if world.functional_mode is not None:
        functional_active=jnp.where(functional.enabled(world,hitter,jnp),world.functional_mode,0)
        union,_=functional.matching(world,hitter,state.positions[hitter],state.ball,profile,state.fatigue[hitter],state.incoming_bounces,jnp)
    central=jnp.bool_(False)
    if cmap is not None:
        local=racket.local_contact(state.positions[hitter],state.ball[:3],hitter,jnp)
        matched,kinds=contact_map.match(cmap,local,profile.body,profile.handedness,state.incoming_bounces,jnp)
        impairment=effective_fatigue(state.fatigue[hitter],profile.fatigue,jnp)
        windows=contact_map.readiness(cmap,profile.body,profile.handedness,state.racket_origins[hitter],impairment,jnp)
        central=(~jnp.any(union))&jnp.any(matched&(windows<=state.preparation_window+1e-6))
    reachable=jnp.where(world.strike_mode==1,jnp.any(union)|central,can_reach(state.positions[hitter],state.ball[:3],profile.body,state.fatigue[hitter],jnp,profile.fatigue))
    valid=reachable&(state.readiness[hitter]<=1e-5)&(state.ball[0]*(2*hitter-1)>0)
    execution=execute(k1,action,state.ball,state.positions[hitter],state.velocities[hitter],
                      state.fatigue[hitter],state.pressure[hitter],profile,hitter,
                      state.incoming_bounces,world.ball,world.air,world.noise_scale,state.preparation_window,
                      state.racket_origins[hitter],world.racket_mode,world.lateral_noise_model,cmap,central,functional_active)
    wrong_hand=(world.strike_mode==1)&(((action.stroke==int(Stroke.FOREHAND))|(action.stroke==int(Stroke.RUNAROUND)))&(hand!=0)|((action.stroke==int(Stroke.BACKHAND))&(hand!=1)))
    wrong_family=(world.racket_mode==1)&(hand<0)&(family_hand<0)
    if world.functional_mode is not None:
        explicit_wrong=~functional.stroke_eligible(world,hitter,state.positions[hitter],state.ball,profile,state.fatigue[hitter],state.incoming_bounces,action.stroke,jnp)
        wrong_hand=jnp.where(functional.expanded(world,hitter,jnp),explicit_wrong,wrong_hand)
        wrong_family=jnp.where(functional.expanded(world,hitter,jnp),False,wrong_family)
    execution=execution._replace(missed=execution.missed|((wrong_hand|wrong_family)&(~central)))
    fatigue=state.fatigue.at[hitter].set(stroke_load(state.fatigue[hitter],execution.workload,profile.fatigue,jnp))
    readiness=state.readiness.at[hitter].set(execution.recovery_delay)
    s=state._replace(fatigue=fatigue,readiness=readiness,shot_count=state.shot_count+1,
                     racket_origins=state.racket_origins.at[hitter].set(execution.followthrough))
    return s,execution,valid,k2


def _step_active(key,state,action,profiles,world):
    hitter=state.hitter
    receiver=1-hitter
    s,execution,valid,k2=prepare_attempt(key,state,action,profiles,world)
    missed=execution.missed|(~valid)
    info=StepInfo(~missed,execution.launch,execution.sampled_target,jnp.zeros(3,state.ball.dtype),
                  jnp.bool_(False),jnp.float32(0),jnp.bool_(False),execution.difficulty,
                  execution.failure_prob,execution.residual,execution.speed_limited,jnp.int32(0),
                  execution.racket_speed,execution.racket_limit,execution.racket_preparation,execution.swing_length,
                  execution.racket_feasible,execution.racket_limited,execution.face_normal,execution.torso_yaw,execution.elbow_angle)
    def failed(_):
        reason=jnp.where(valid,int(Reason.MISSED_CONTACT),int(Reason.INVALID_CONTACT)).astype(jnp.int32)
        return s._replace(done=jnp.bool_(True),winner=jnp.where(valid,receiver,-1).astype(jnp.int32),reason=reason),info
    def successful(_):
        e=simulate_exchange(execution.launch,s,hitter,profiles,action.recovery*(1-2*hitter),world,k2)
        limit=(s.shot_count>=world.max_shots)&e.contact
        reason=jnp.where(limit,int(Reason.SHOT_LIMIT),e.reason).astype(jnp.int32)
        done=(reason!=int(Reason.ACTIVE))
        # A net event after one legal bounce is treated as a no-return win
        # in this version (advanced over-net spin-back rule is deferred).
        winner=outcome(reason,e.bounces,hitter)
        next_state=RallyState(e.ball,e.positions,e.velocities,e.fatigue,e.readiness,
                              s.pressure,jnp.where(e.contact,receiver,hitter).astype(jnp.int32),
                              e.bounces,e.preparation_window,s.elapsed+e.time,s.shot_count,done,
                              winner.astype(jnp.int32),reason,e.racket_origins)
        return next_state,info._replace(first_landing=e.landing,landed=e.landed,
                                       duration=e.time,contact=e.contact,physics_steps=e.steps)
    return jax.lax.cond(missed,failed,successful,operand=None)


@jax.jit
def step(key,state,action,profiles,world=World()):
    """One decision-to-decision transition, no intermediate hidden history."""
    return jax.lax.cond(state.done,lambda _: (state,_empty_info(state)),
                        lambda _: _step_active(key,state,action,profiles,world),operand=None)


@jax.jit
def batch_step(keys,states,actions,profiles,world=World()):
    """Independent rally transitions; pair profiles have leading batch axis."""
    return jax.vmap(lambda k,s,a,p:step(k,s,a,p,world))(keys,states,actions,profiles)


@partial(jax.jit,static_argnames=("chunk",))
def batch_step_grouped(keys,states,actions,profiles,world=World(),chunk=8):
    """Dispatch independent active points in small groups, skip finished groups.

    Same scalar step, same random key per point, same output ordering. The
    changed XLA vector width may change float32 rounding; do not claim bitwise
    identity with the historical full-width backend.
    """
    n=states.done.shape[0]
    if n%chunk:raise ValueError("chunk must divide batch size")
    order=jnp.argsort(states.done.astype(jnp.int32),stable=True)
    def pack(x):return x[order].reshape((n//chunk,chunk)+x.shape[1:])
    grouped=jax.tree.map(pack,(keys,states,actions,profiles))
    def take(g):
        k,s,a,p=g
        return jax.lax.cond(jnp.any(~s.done),lambda _:batch_step(k,s,a,p,world),
                            lambda _:(s,jax.vmap(_empty_info)(s)),None)
    result=jax.lax.map(take,grouped);inverse=jnp.argsort(order)
    return jax.tree.map(lambda x:x.reshape((n,)+x.shape[2:])[inverse],result)


def _stage_attempt(key,state,action,profiles,world):
    hitter=state.hitter
    receiver=1-hitter
    s,execution,valid,k2=prepare_attempt(key,state,action,profiles,world)
    missed=execution.missed|(~valid)
    info=StepInfo(~missed,execution.launch,execution.sampled_target,jnp.zeros(3,state.ball.dtype),
                  jnp.bool_(False),jnp.float32(0),jnp.bool_(False),execution.difficulty,
                  execution.failure_prob,execution.residual,execution.speed_limited,jnp.int32(0),
                  execution.racket_speed,execution.racket_limit,execution.racket_preparation,execution.swing_length,
                  execution.racket_feasible,execution.racket_limited,execution.face_normal,execution.torso_yaw,execution.elbow_angle)
    reason=jnp.where(valid,int(Reason.MISSED_CONTACT),int(Reason.INVALID_CONTACT)).astype(jnp.int32)
    fallback=s._replace(done=jnp.bool_(True),winner=jnp.where(valid,receiver,-1).astype(jnp.int32),reason=reason)
    fallback=jax.tree.map(lambda a,b:jnp.where(state.done,a,b),state,fallback)
    info=jax.tree.map(lambda a,b:jnp.where(state.done,a,b),_empty_info(state),info)
    return (~state.done)&(~missed),s,k2,fallback,info


def _stage_flight(k2,s,action,profiles,world,info,intent=0):
    hitter=s.hitter
    receiver=1-hitter
    e=simulate_exchange(info.launch,s,hitter,profiles,action.recovery*(1-2*hitter),world,k2,intent=intent)
    limit=(s.shot_count>=world.max_shots)&e.contact
    reason=jnp.where(limit,int(Reason.SHOT_LIMIT),e.reason).astype(jnp.int32)
    done=(reason!=int(Reason.ACTIVE))
    # A net event after one legal bounce is treated as a no-return win
    # in this version (advanced over-net spin-back rule is deferred).
    winner=outcome(reason,e.bounces,hitter)
    next_state=RallyState(e.ball,e.positions,e.velocities,e.fatigue,e.readiness,
                  s.pressure,jnp.where(e.contact,receiver,hitter).astype(jnp.int32),
                  e.bounces,e.preparation_window,s.elapsed+e.time,s.shot_count,done,
                  winner.astype(jnp.int32),reason,e.racket_origins)
    return next_state,info._replace(first_landing=e.landing,landed=e.landed,
                       duration=e.time,contact=e.contact,physics_steps=e.steps)


@partial(jax.jit, static_argnames=("chunk",))
def batch_step_staged(keys,states,actions,profiles,world=World(),chunk=8):
    """Prepare all attempts then dispatch flight only for successful launches."""
    n=states.done.shape[0]
    if n%chunk:raise ValueError("chunk must divide batch size")
    success,s,k2,fallback,info=jax.vmap(lambda k,x,a,p:_stage_attempt(k,x,a,p,world))(keys,states,actions,profiles)
    order=jnp.argsort((~success).astype(jnp.int32),stable=True)
    def pack(x):return x[order].reshape((n//chunk,chunk)+x.shape[1:])
    grouped=jax.tree.map(pack,(success,s,k2,actions,profiles,fallback,info))
    def take(g):
        ok,st,kk,a,p,fb,inf=g
        def fly(_):
            results=jax.vmap(lambda k,x,a,p,i:_stage_flight(k,x,a,p,world,i))(kk,st,a,p,inf)
            return jax.tree.map(lambda x,y:jnp.where(ok.reshape((chunk,)+(1,)*(x.ndim-1)),x,y),results,(fb,inf))
        return jax.lax.cond(jnp.any(ok),fly,lambda _:(fb,inf),None)
    result=jax.lax.map(take,grouped);inverse=jnp.argsort(order)
    return jax.tree.map(lambda x:x.reshape((n,)+x.shape[2:])[inverse],result)
