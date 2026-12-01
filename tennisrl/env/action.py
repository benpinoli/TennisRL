"""High-level intent and physically limited stochastic stroke execution."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from tennisrl.players import contact_map,joint_impact,functional
from tennisrl.physics import core
from tennisrl.players.profiles import Stroke
from tennisrl.players.fatigue import execution_factors, effective_body, effective_fatigue
from tennisrl.players.movement import reach_radius
from tennisrl.players import racket,strike_zone


LATERAL_NOISE_SCALE_V8 = .37
LATERAL_PACE_COEFFICIENT_V8 = .05


def lateral_error_multiplier(raw_difficulty, difficulty, pace, sigma, model):
    """V8 changes only lateral placement noise; V7 remains a control.

    Remove most of the shared 0.35*p² pace penalty from this axis,
    retaining all other conditional difficulty factors and correlations.
    """
    lateral_difficulty = jnp.clip(raw_difficulty-(.35-LATERAL_PACE_COEFFICIENT_V8)*pace**2,0.,3.)
    return jnp.where(model==1,sigma*LATERAL_NOISE_SCALE_V8*(1+lateral_difficulty)/(1+difficulty),sigma)


class Action(NamedTuple):
    """Hitter-centric intent. Rotate both horizontal axes for player 1.

    target (m): positive x is the opponent's court, y is lateral.
    pace: [0,1] requested effort within the stroke's speed capability.
    spin: normalized (axial, topspin, sidespin), each [-1,1]; converted to
          a 3D physical angular velocity vector relative to shot heading.
    stroke: Stroke value. recovery (m): hitter-side x < 0, lateral y.
    """
    target: object
    pace: object
    spin: object
    stroke: object
    recovery: object


def requested_spin_rpm(request, table, kind):
    """.40 requests ordinary topspin; 1 requests the ceiling, before errors."""
    request=jnp.clip(request,-1.,1.)
    top=request[1]
    ref=table.topspin_reference[kind]
    cap=table.topspin_limit[kind]
    positive=jnp.where(top<=.4,ref*top/.4,ref+(cap-ref)*(top-.4)/.6)
    return jnp.stack((request[0]*table.axialspin_limit[kind],
                      jnp.where(top>=0,positive,top*table.backspin_limit[kind]),
                      request[2]*table.sidespin_limit[kind]))


class Execution(NamedTuple):
    launch: object
    sampled_target: object
    missed: object
    failure_prob: object
    difficulty: object
    workload: object
    recovery_delay: object
    preparation: object
    residual: object
    speed_limited: object
    racket_speed: object
    racket_limit: object
    racket_preparation: object
    swing_length: object
    racket_feasible: object
    racket_limited: object
    followthrough: object
    face_normal: object
    torso_yaw: object
    elbow_angle: object
    racket_velocity: object  # global velocity immediately before collision (audit)


def integrate_duration(state, time, ball, air, steps=20):
    """Free flight over a prescribed duration for the inverse aim solver."""
    dt = time / steps
    return jax.lax.fori_loop(0,steps,
                            lambda _,s:core.rk4(s,dt,ball,air,jnp),state)


def solve_launch(position, target, horizontal_speed, omega, max_speed, ball, air):
    """Approximately solve desired landing position given spin and pace.

    Start with the analytic quadratic-horizontal-drag time of flight, then
    solve endpoint position via fixed-time shooting corrections. This is
    not a perfect action-to-outcome map: speed caps, net events and execution
    noise can lead to misses or infeasible targets.
    """
    displacement = target-position
    distance = jnp.linalg.norm(displacement[:2])
    direction = displacement[:2]/jnp.maximum(distance,1e-6)
    k = .5*air.density*ball.drag*jnp.pi*ball.radius**2/ball.mass
    # log(1+k*v*t)/k = horizontal distance under pure quadratic drag.
    drag_time = jnp.expm1(jnp.clip(k*distance,0.,3.))/(jnp.maximum(k,1e-8)*horizontal_speed)
    time = jnp.clip(jnp.where(k>1e-8,drag_time,distance/horizontal_speed),.10,4.0)
    v0 = jnp.concatenate((direction*horizontal_speed,
                          jnp.reshape(displacement[2]/time+.5*air.gravity*time,(1,))))
    def correction(_,velocity):
        initial = jnp.concatenate((position,velocity,omega))
        end = integrate_duration(initial,time,ball,air)
        error = target-end[:3]
        # Approximate the endpoint Jacobian using drag-adjusted sensitivity.
        scale = (1+.6*k*jnp.linalg.norm(velocity)*time)/time
        return velocity+jnp.clip(scale*error,-15.,15.)
    velocity = jax.lax.fori_loop(0,5,correction,v0)
    magnitude = jnp.linalg.norm(velocity)
    limited = magnitude>max_speed
    velocity=velocity*jnp.minimum(1.,max_speed/jnp.maximum(magnitude,1e-8))
    launch=jnp.concatenate((position,velocity,omega))
    endpoint=integrate_duration(launch,time,ball,air)
    residual=jnp.linalg.norm(endpoint[:3]-target)
    return launch,residual,limited


def preferred_stroke(hitter, player, ball, position, bounce_count):
    """Choose ordinary stroke family from incoming geometry, not strategy."""
    forward=1-2*hitter
    local_y=forward*(ball[1]-position[1])
    forehand=(-player.handedness*local_y)>=0
    base=jnp.where(forehand,int(Stroke.FOREHAND),int(Stroke.BACKHAND))
    overhead=(ball[2]>1.12*player.body.height)&(jnp.linalg.norm(ball[3:6])<23.)
    volley=(bounce_count==0)&(jnp.abs(ball[0])<6.5)
    return jnp.where(volley,int(Stroke.VOLLEY),jnp.where(overhead,int(Stroke.OVERHEAD),base)).astype(jnp.int32)


def execute(key, action, incoming, position, velocity, fatigue, pressure, profile,
            hitter, bounce_count, ball, air, noise_scale=1., preparation_window=1.,
            racket_origin=None, racket_mode=0, lateral_noise_model=1,capability=None,central=False,functional_active=None):
    """Conditional intention-to-execution distribution with bounded output."""
    table=profile.strokes
    kind=jnp.clip(action.stroke,0,len(Stroke)-1)
    forward=1-2*hitter
    pace=jnp.clip(action.pace,0.,1.)
    pace_factor,spin_factor,error_factor=execution_factors(fatigue,profile.fatigue,jnp)
    impairment=effective_fatigue(fatigue,profile.fatigue,jnp)
    b=effective_body(profile.body,fatigue,profile.fatigue,jnp)
    speed=jnp.linalg.norm(velocity)
    reach=jnp.linalg.norm(incoming[:2]-position)/jnp.maximum(
        reach_radius(incoming[2],profile.body,fatigue,jnp,profile.fatigue),.05)
    height_error=jnp.abs(incoming[2]/b.height-table.preferred_height[kind])/jnp.maximum(table.height_tolerance[kind],.1)
    motion=speed/jnp.maximum(b.max_speed,.1)
    incoming_speed=jnp.linalg.norm(incoming[3:6])
    incoming_spin=jnp.linalg.norm(incoming[6:9])*60/(2*jnp.pi)
    side=-profile.handedness*forward*(incoming[1]-position[1])
    wrong_side=((kind==int(Stroke.FOREHAND))&(side<-.25))|((kind==int(Stroke.BACKHAND))&(side>.25))
    specialized=((kind==int(Stroke.VOLLEY))&(bounce_count>0))|((kind==int(Stroke.HALF_VOLLEY))&(bounce_count==0))
    specialized=specialized|((kind==int(Stroke.OVERHEAD))&(incoming[2]<b.height*.9))
    preparation=table.preparation[kind]*(1+.3*impairment[1]+.3*impairment[2])
    contact=racket.local_contact(position,incoming[:3],hitter,jnp)
    origin=racket.ready_pose(b,jnp) if racket_origin is None else racket_origin
    quality=jnp.float32(1.)
    refined=jnp.bool_(False)
    if functional_active is not None:
        refined=jnp.asarray(functional_active)>=4
        functional_active=jnp.asarray(functional_active)>0
        q=functional.quality(contact,b,table,kind,profile.handedness,jnp,refined)
        # Functional dynamic-balance prior; compact redirects need less
        # kinetic-chain transfer than driven groundstrokes.
        compact=(kind==2)|(kind==3)|(kind==5)|(kind==6)|(kind==8)
        motion_quality=1.-jnp.where(compact,.10,.18)*jnp.clip(motion/jnp.maximum(profile.balance,.5),0.,1.)**2
        q=q*jnp.where(refined,motion_quality,1.)
        quality=jnp.where(functional_active,q,1.)
        preparation=jnp.where(functional_active,functional.ready_time(origin,contact,b,impairment,table,kind,profile.handedness,jnp),preparation)
        spin_factor=spin_factor*(.55+.45*quality)
    if capability is not None:
        # A witnessed joint trajectory already budgets preparation time.
        # Do not impose a second legacy stroke-table timing penalty.
        def certified_required(_):
            matches,kinds=contact_map.match(capability,contact,profile.body,profile.handedness,bounce_count,jnp)
            times=contact_map.readiness(capability,profile.body,profile.handedness,origin,impairment,jnp)
            need=jnp.min(jnp.where(matches&(kinds==kind),times,jnp.inf))
            return jnp.where(jnp.isfinite(need),need,1e3)
        preparation=jax.lax.cond(central&capability.joint_timing_difficulty,certified_required,lambda _:preparation,None)
    insufficient=jnp.maximum(0.,preparation-preparation_window)/jnp.maximum(preparation,.01)
    raw_difficulty=(.27*jnp.maximum(0.,reach-.35)+.24*height_error+.35*motion/profile.balance+
                        .16*incoming_speed/35+.11*incoming_spin/4500+
                        .30*wrong_side+.3*specialized+.35*pace**2+.6*insufficient+.65*(1-quality))
    difficulty=jnp.clip(raw_difficulty,0.,3.)
    side_specific=(kind!=int(Stroke.FOREHAND))&(kind!=int(Stroke.BACKHAND))&(kind!=int(Stroke.RUNAROUND))
    side_error=jnp.where(side_specific&(side<0),jnp.clip(table.depth_sigma[int(Stroke.BACKHAND)]/table.depth_sigma[int(Stroke.FOREHAND)],.7,1.6),1.)
    sigma=error_factor*(1+difficulty)*(1+profile.pressure_sensitivity*pressure)*side_error/jnp.maximum(profile.timing_precision,.1)
    sigma=sigma*jnp.where(refined,1.+.90*(1-quality),1.)
    z=jax.random.normal(key,(7,),dtype=incoming.dtype)*noise_scale
    # Positive depth/lateral correlation; no clipping to court lines.
    depth_error=table.depth_sigma[kind]*sigma*z[0]
    lateral_sigma=lateral_error_multiplier(raw_difficulty,difficulty,pace,sigma,lateral_noise_model)
    lateral_error=table.lateral_sigma[kind]*lateral_sigma*(.18*z[0]+.983666*z[1])
    sampled_target=(jnp.clip(action.target,jnp.array([.1,-6.]),jnp.array([15.,6.]))+
                    jnp.stack((depth_error,lateral_error)))*forward
    target=jnp.concatenate((sampled_target,jnp.reshape(jnp.asarray(ball.radius,dtype=incoming.dtype),(1,))))
    # Other stroke types also inherit the side-specific capability ratio.
    # Explicit FH/BH/overhead rows already contain their own capability.
    general=(kind!=int(Stroke.FOREHAND))&(kind!=int(Stroke.BACKHAND))&(kind!=int(Stroke.OVERHEAD))&(kind!=int(Stroke.RUNAROUND))
    back=side<0
    side_pace=jnp.where(general&back,jnp.clip(table.max_speed[int(Stroke.BACKHAND)]/table.max_speed[int(Stroke.FOREHAND)],.65,1.25),1.)
    max_speed=table.max_speed[kind]*pace_factor*profile.strength*side_pace
    max_speed=max_speed*jnp.clip(1-.12*difficulty,.65,1.)*quality
    h_min=jnp.minimum(table.min_speed[kind],max_speed*.75)
    desired=h_min+pace*(max_speed*.91-h_min)
    horizontal_speed=jnp.clip(desired*(1+table.pace_sigma[kind]*sigma*z[2]),2.,max_speed)
    requested=jnp.clip(action.spin,-1.,1.)
    # Slices describe a cut/downward stroke; do not command positive top
    # as if it were a groundstroke. Actual rebound may retain incoming spin.
    cut=(kind==int(Stroke.SLICE))|(kind==int(Stroke.DROP))
    requested=requested.at[1].set(jnp.where((racket_mode==1)&cut,jnp.minimum(requested[1],0.),requested[1]))
    height_spin=jnp.where(racket_mode==1,racket.height_spin_factor(incoming[2],b,ball.radius,jnp),1.)
    requested_rpm=requested_spin_rpm(requested,table,kind)
    requested_rpm=requested_rpm.at[1].set(jnp.where(requested_rpm[1]>0,requested_rpm[1]*height_spin,requested_rpm[1]))
    spins=requested_rpm*spin_factor+table.spin_sigma[kind]*sigma*z[3:6]
    spins=jnp.clip(spins,-jnp.stack((table.axialspin_limit[kind],table.backspin_limit[kind],
                                   table.sidespin_limit[kind]))*spin_factor,
                          jnp.stack((table.axialspin_limit[kind],jnp.where((racket_mode==1)&cut,0.,table.topspin_limit[kind]*height_spin),
                                     table.sidespin_limit[kind]))*spin_factor)
    aim=target[:2]-incoming[:2]
    axis=aim/jnp.maximum(jnp.linalg.norm(aim),1e-6)
    omega=jnp.array([spins[0]*axis[0]-spins[1]*axis[1],
                     spins[0]*axis[1]+spins[1]*axis[0],spins[2]])*(2*jnp.pi/60)
    desired_launch,residual,limited=solve_launch(incoming[:3],target,horizontal_speed,omega,max_speed,ball,air)
    hand_sign=jnp.where(back,profile.handedness,-profile.handedness)
    def constrained(_):
        return racket.solve_impact(incoming,desired_launch,origin,contact,velocity,racket.stroke_body(b,kind,jnp),impairment,jnp.maximum(0.,preparation_window-preparation),
                                   table.swing_length[kind],table.racket_speed_fraction[kind],hitter,ball,hand_sign,jnp,kind)
    def legacy(_):
        zero=jnp.zeros(3,incoming.dtype);scalar=jnp.float32(0.)
        return racket.Impact(desired_launch,zero,zero,zero,zero,scalar,scalar,scalar,jnp.bool_(True),jnp.bool_(False),contact,scalar)
    def old_impact(_):return jax.lax.cond(racket_mode==1,constrained,legacy,operand=None)
    if functional_active is not None:
        impact=jax.lax.cond(functional_active,lambda _:functional.impact(incoming,desired_launch,contact,velocity,b,impairment,preparation_window,preparation,table,kind,quality,max_speed,spin_factor,hitter,ball),old_impact,None)
    else:impact=old_impact(None)
    if capability is not None:
        # For a newly reachable patch, choose only a stored witness motion.
        # The physical collision, not the requested tactical launch, is used.
        def witnessed(_):
            centers,faces,vels,omegas,windows,_,valid,families=contact_map.profile(capability,profile.body,profile.handedness,jnp)
            matches,kinds=contact_map.match(capability,contact,profile.body,profile.handedness,bounce_count,jnp)
            times=contact_map.readiness(capability,profile.body,profile.handedness,origin,impairment,jnp)
            capacity=1.-.25*impairment[1]-.15*impairment[2]
            sign=jnp.array([forward,forward,1.],dtype=incoming.dtype)
            torso=jnp.concatenate((velocity,jnp.zeros(1,incoming.dtype)))
            qs,dqs,Ms,Minvs,Js,angularJs,gravities,lo,hi,rates,trunk,torque=contact_map.dynamics(capability,profile.body,jnp)
            reflect=jnp.array([1.,profile.handedness,1.],dtype=incoming.dtype)
            axial=jnp.array([profile.handedness,1.,profile.handedness],dtype=incoming.dtype)
            vin=(incoming[3:6]-torso)*sign*reflect;win=incoming[6:9]*sign*axial
            def candidate(center,face,w,match,q,dq,M,Minv,J,Jomega,gravity):
                # Solve in reference right-arm body-relative coordinates.
                delta=(contact-center)*reflect;n=face*reflect
                tan=delta-jnp.dot(delta,n)*n
                Jc=J+jax.vmap(lambda omega:jnp.cross(omega,tan),in_axes=1,out_axes=1)(Jomega)
                dq=dq*capacity;vr=Jc@dq
                mass=ball.mass;I=mass*ball.radius**2*ball.inertia_ratio
                arm=-ball.radius*n;slip=vr-(vin+jnp.cross(win,arm))
                W=Jc@Minv@Jc.T+jnp.eye(3)/mass+(ball.radius**2/I)*(jnp.eye(3)-jnp.outer(n,n))
                impulse,imp_ok=joint_impact.impulse_solve(slip,n,W,b.racket_restitution,b.racket_friction,jnp)
                vo=vin+impulse/mass;wo=win+jnp.cross(arm,impulse)/I
                dq_after=dq-Minv@Jc.T@impulse
                before=.5*mass*jnp.dot(vin,vin)+.5*I*jnp.dot(win,win)+.5*dq@M@dq
                after=.5*mass*jnp.dot(vo,vo)+.5*I*jnp.dot(wo,wo)+.5*dq_after@M@dq_after
                follow_ok,end,braking=joint_impact.postimpact(q,dq_after,M,gravity,lo,hi,rates,trunk,torque,profile.body,capacity)
                cap=b.racket_max_speed*table.racket_speed_fraction[kind]
                legal=match&(w<=preparation_window+1e-6)&(jnp.linalg.norm(vr)<=cap+1e-5)&follow_ok&imp_ok&(after<=before+1e-4)&(vo[0]+torso[0]*forward>0)
                actual=vr*reflect*sign+torso;normal=face*sign;vo=vo*reflect*sign+torso;wo=wo*axial*sign
                launch=jnp.concatenate((incoming[:3],vo,wo));score=jnp.sum((vo-desired_launch[3:6])**2)+.0001*jnp.sum((wo-desired_launch[6:9])**2)
                return racket.Impact(launch,actual,actual,normal,impulse*reflect*sign,cap,w,jnp.linalg.norm(vr)*.14*.5,legal,jnp.bool_(True),end*reflect,braking),score
            entries,scores=jax.vmap(candidate)(centers,faces,times,matches&(kinds==kind)&valid,qs,dqs,Ms,Minvs,Js,angularJs,gravities)
            chosen=jnp.argmin(jnp.where(entries.feasible,scores,1e12))
            result=jax.tree.map(lambda x:x[chosen],entries)
            # Return finite diagnostics for a rejected template instead of inf.
            return result._replace(preparation_required=jnp.where(jnp.isfinite(result.preparation_required),result.preparation_required,1e3))
        impact=jax.lax.cond(central,witnessed,lambda _:impact,None)

    launch=impact.launch
    limited=limited|impact.limited
    # A failed contact is distinct from a successfully struck ball landing out.
    failure=jnp.clip(table.failure_prob[kind]*(1+difficulty)**2*error_factor*
                     (1+profile.pressure_sensitivity*pressure)*jnp.where(refined,1.+.80*(1-quality),1.),0.,.65)
    # Independent uniform variate derived from the final normal.
    uniform=jax.scipy.special.ndtr(z[6]/jnp.maximum(noise_scale,1e-8))
    invalid_family=(~strike_zone.height_eligible(incoming[2],b,kind,jnp))|((kind==int(Stroke.VOLLEY))&(bounce_count>0))|((kind==int(Stroke.HALF_VOLLEY))&((bounce_count==0)|(incoming[2]>.40*b.height)|(incoming[5]<0.)))|((kind==int(Stroke.OVERHEAD))&(incoming[2]<.90*b.height))
    timing_required=racket.stroke_ready_time(origin,contact,b,impairment,table,kind,jnp,profile.handedness)
    if functional_active is not None:timing_required=jnp.where(functional_active,preparation,timing_required)
    timing_ok=(racket_mode==0)|(preparation_window+1e-5>=timing_required)
    timing_ok=jnp.where(central,preparation_window+1e-5>=impact.preparation_required,timing_ok)
    missed=((uniform<failure)&(noise_scale>0))|(~impact.feasible)|(~timing_ok)|((racket_mode==1)&((jnp.linalg.norm(impact.impulse)<1e-6)|invalid_family))
    workload=table.energy[kind]*(.28+.55*pace**2+.12*difficulty)
    recovery=table.recovery[kind]*(1+.5*impairment[0]+.5*impairment[1])*(1+.25*difficulty)
    recovery=jnp.maximum(recovery,impact.braking_time)
    def joint_diag(_):
        _,yaw,elbow=racket.joint_geometry(contact,impact.face_normal,b,jnp.maximum(0.,preparation_window-preparation),kind,hand_sign,hitter,jnp)
        return yaw,elbow
    if functional_active is not None:yaw,elbow=jax.lax.cond(functional_active,lambda _:(jnp.float32(0.),jnp.float32(0.)),joint_diag,None)
    else:yaw,elbow=joint_diag(None)
    functional_selected=jnp.bool_(False) if functional_active is None else functional_active
    return Execution(launch,sampled_target,missed,failure,difficulty,workload,
                     recovery,preparation,residual,limited,jnp.linalg.norm(impact.racket_velocity-jnp.concatenate((velocity,jnp.zeros(1,velocity.dtype))))*jnp.where(racket_mode==1,1.,0.),impact.speed_limit,
                     jnp.where(central|functional_selected,impact.preparation_required,jnp.where(racket_mode==1,jnp.maximum(impact.preparation_required+preparation,timing_required),impact.preparation_required)),impact.swing_length,impact.feasible & timing_ok,impact.limited,impact.followthrough,impact.face_normal,yaw,elbow,impact.racket_velocity)
