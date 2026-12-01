"""Record actual simulator substeps for playback, without changing training."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
from tennisrl.env.rally import step,prepare_attempt,simulate_exchange,forecast_intercept,_receiver_window,_stage_attempt,_stage_flight
from tennisrl.env.state import World,Reason,validate_state,observe,get_profile
from tennisrl.policies import grid,network,scripted,context
from tennisrl.players.profiles import Stroke
from tennisrl.players import strike_zone,racket,split_step,functional
from tennisrl.players.fatigue import effective_fatigue,effective_body
from tennisrl.physics import core
from .policies import choose


@jax.jit
def record_exchange(key,state,action,profiles,world=World()):
    prepared,execution,_,flight_key=prepare_attempt(key,state,action,profiles,world)
    return simulate_exchange(execution.launch,prepared,state.hitter,profiles,
                             action.recovery*(1-2*state.hitter),world,flight_key,
                             record=True)


@jax.jit
def record_exchange_diagnostic(key,state,action,profiles,world=World(),intent=0):
    """Read-only receiver audit from the recorded actual integration steps."""
    prepared,execution,_,flight_key=prepare_attempt(key,state,action,profiles,world)
    receiver=1-state.hitter
    rp=get_profile(profiles,receiver)
    result,trace=simulate_exchange(execution.launch,prepared,state.hitter,profiles,
                         action.recovery*(1-2*state.hitter),world,flight_key,record=True,intent=intent)
    forecast=forecast_intercept(execution.launch,prepared,receiver,rp,world,intent=intent)
    rb,wait,_=_receiver_window(rp,prepared.fatigue[receiver],prepared.readiness[receiver])
    imp=effective_fatigue(prepared.fatigue[receiver],rp.fatigue,jnp)
    reaction=rb.reaction_time*(1-rp.anticipation)
    motor_wait=split_step.motor_wait(reaction,prepared.readiness[receiver],world.split_step_mode,jnp)
    peak=split_step.shared_peak(rb.mass,imp,jnp)
    origin=racket.recover(prepared.racket_origins[receiver],rb,imp,
                          jnp.maximum(0.,wait-prepared.readiness[receiver]),jnp)
    def audit(e):
        ball=e.ball;position=e.positions[receiver];fat=e.fatigue[receiver]
        offsets,width,depth,height_ok,kinds=strike_zone.options(ball[2],rp.body,fat,
            rp.handedness,receiver,e.bounces,jnp,rp.fatigue,world.ball.radius)
        if world.functional_mode is not None:offsets,width,depth,height_ok,kinds=functional.options(world,receiver,ball[2],rp,fat,e.bounces,jnp)
        delta=ball[:2]-position;err=delta-offsets
        base=jnp.tile(offsets[:2,1],offsets.shape[0]//2)
        compact=jnp.tile(jnp.array([False,False,True,True,True,True,False,False]),offsets.shape[0]//8)
        lo=jnp.minimum(base,offsets[:,1])-width/2;hi=jnp.maximum(base,offsets[:,1])+width/2
        lateral_gap=jnp.where(compact,jnp.maximum(jnp.maximum(lo-delta[1],delta[1]-hi),0.),
                              jnp.maximum(jnp.abs(err[:,1])-width/2,0.))
        if world.functional_mode is not None:lateral_gap=jnp.where(functional.expanded(world,receiver,jnp),jnp.maximum(jnp.abs(err[:,1])-width/2,0.),lateral_gap)
        gap=jnp.hypot(jnp.maximum(jnp.abs(err[:,0])-depth/2,0.),lateral_gap)
        gap=jnp.where(height_ok,gap,jnp.inf)
        matched,_=strike_zone.matching_options(position,ball[:3],rp.body,fat,rp.handedness,
                                               receiver,e.bounces,jnp,rp.fatigue,world.ball.radius)
        if world.functional_mode is not None:matched,_=functional.matching(world,receiver,position,ball,rp,fat,e.bounces,jnp)
        local=racket.local_contact(position,ball[:3],receiver,jnp)
        impairment=effective_fatigue(fat,rp.fatigue,jnp)
        times=jax.vmap(lambda k:functional.timing(world,receiver,origin,local,rp.body,impairment,rp.strokes,k,rp.handedness,jnp))(kinds)
        margins=jnp.maximum(0.,e.time-wait)-times
        ready=matched&(margins>=-1e-6)
        best=jnp.argmax(jnp.where(matched,margins,-jnp.inf))
        nearest=jnp.where(jnp.any(matched),best,jnp.argmin(gap))
        timing=(~forecast.found)|(e.time>=forecast.planned_time-.05)|((intent==0)&jnp.any(ready&(kinds==int(Stroke.VOLLEY))))
        on_side=ball[0]*(2*receiver-1)>0
        active=(e.reason==int(Reason.ACTIVE))&on_side
        return (jnp.min(gap),margins[nearest],kinds[nearest],jnp.any(matched),
                jnp.any(ready),timing,active,e.readiness[receiver],jnp.maximum(0.,e.time-wait))
    diagnostics=jax.vmap(audit)(trace)
    return result,trace,forecast,wait,motor_wait,peak,diagnostics


choose_jit=jax.jit(choose)
decode_jit=jax.jit(grid.decode)
controller_attempt=jax.jit(_stage_attempt)
controller_flight=jax.jit(_stage_flight)


def _frame(ball,positions,velocities,fatigue,time,shot,hitter,bounces,event=""):
    return dict(t=float(time),ball=np.asarray(ball).tolist(),
                players=np.asarray(positions).tolist(),velocity=np.asarray(velocities).tolist(),
                fatigue=np.asarray(fatigue).tolist(),shot=int(shot),hitter=int(hitter),
                bounces=int(bounces),event=event)


def record_point(key,state,profiles,kinds,bank,world=World(),greedy=False,frame_stride=None,defense_diagnostics=False,
                 controller_params=None,controller_side=-1,first_attempt_keys=None):
    """One fully simulated point with actual physics samples and action metadata.

    The same splitting convention as evaluation.policies.point is used.
    For an optional learned receiver controller, controller_side=-2 applies
    it to both players; -1 leaves both fixed, 0 or 1 selects one player.
    Every terminal decision is verified against ordinary step, so replay
    does not interpolate player paths or substitute a different simulator.
    """
    if frame_stride is None:
        frame_stride=max(1,round(1/(30*min(float(world.dt),1/360) if world.strike_mode==1 else 30*float(world.dt))))
    if frame_stride<1:
        raise ValueError("frame_stride must be positive")
    validate_state(state,profiles,world)
    frames=[];shots=[]
    initial=state
    host_profiles=jax.device_get(profiles)
    individuals=[jax.tree.map(lambda a:a[i],host_profiles) for i in range(2)]
    while not bool(state.done):
        key,k1,k2=jax.random.split(key,3)
        if not shots and first_attempt_keys is not None:k1,k2=first_attempt_keys
        hitter=int(state.hitter)
        choice=choose_jit(k1,kinds[hitter],bank,state,profiles,world,greedy)
        action=decode_jit(choice,state,profiles,world)
        intent=jnp.int32(0);controller_probs=None
        if controller_params is None:
            next_state,info=step(k2,state,action,profiles,world)
        else:
            from tennisrl.training import controller as controller_policy
            ok,prepared,fkey,fallback,info=controller_attempt(k2,state,action,profiles,world)
            if bool(ok):
                if controller_side==-2 or 1-hitter==controller_side:
                    x=controller_policy.features(prepared,info.launch,profiles,world)
                    logits,_=controller_policy.forward(controller_params,x)
                    controller_probs=np.asarray(jax.nn.softmax(logits)).tolist()
                    intent=jax.random.categorical(jax.random.fold_in(k2,421),logits).astype(jnp.int32)
                next_state,info=controller_flight(fkey,prepared,action,profiles,world,info,intent)
            else:
                next_state=fallback
        n=int(next_state.shot_count)
        start=float(state.elapsed)
        sign=1-2*hitter
        row=dict(number=n,hitter=hitter,stroke=Stroke(int(action.stroke)).name.replace("_"," ").title(),
                 intended_target=(np.asarray(action.target)*sign).tolist(),
                 sampled_target=np.asarray(info.sampled_target).tolist(),
                 recovery=(np.asarray(action.recovery)*sign).tolist(),
                 effort=float(action.pace),desired_spin=np.asarray(action.spin).tolist(),
                 launched=bool(info.launched),duration=float(info.duration),start=start,
                 end=float(next_state.elapsed),reason=Reason(int(next_state.reason)).name,
                 failure_prob=float(info.failure_prob),difficulty=float(info.difficulty),
                 landed=bool(info.landed),
                 first_landing=np.asarray(info.first_landing).tolist() if info.landed else None,
                 launch_speed=float(np.linalg.norm(info.launch[3:6])) if info.launched else None,
                 launch_spin_rpm=(np.asarray(info.launch[6:])*60/(2*np.pi)).tolist() if info.launched else None)
        row.update(racket_speed=float(info.racket_speed),racket_limit=float(info.racket_limit),racket_preparation=float(info.racket_preparation),swing_length=float(info.swing_length),racket_feasible=bool(info.racket_feasible),racket_limited=bool(info.racket_limited),preparation_window=float(state.preparation_window),face_normal=np.asarray(info.face_normal).tolist(),torso_yaw_deg=float(info.torso_yaw)*180/np.pi,elbow_angle_deg=float(info.elbow_angle)*180/np.pi)
        row["contact_side"]=int(strike_zone.contact_side(np.asarray(state.positions[hitter]),np.asarray(state.ball[:3]),
            individuals[hitter].body,np.asarray(state.fatigue[hitter]),individuals[hitter].handedness,hitter,np,
            individuals[hitter].fatigue,world.ball.radius,int(action.stroke))) if world.strike_mode==1 else None
        if world.functional_mode is not None:
            pr=individuals[hitter]
            old,_=strike_zone.matching_options(np.asarray(state.positions[hitter]),np.asarray(state.ball[:3]),pr.body,np.asarray(state.fatigue[hitter]),pr.handedness,hitter,state.incoming_bounces,np,pr.fatigue,world.ball.radius)
            row["functional_model"]=bool(functional.enabled(world,hitter,np));row["functional_new_contact"]=bool(row["functional_model"] and not np.any(old))
        policy_id=int(kinds[hitter])
        if policy_id>=scripted.N_BASELINES:
            params=network.bank_get(bank,policy_id-scripted.N_BASELINES)
            obs=observe(state,profiles,state.hitter,world=world)
            logits,_=network.forward(params,obs)
            row["policy_probs"]=[np.asarray(jnp.exp(lp)).tolist() for lp in grid.conditional_logps(logits,choice,params.action_w)]
            row["action_indices"]=np.asarray(choice).tolist()
            if obs.shape[-1]>=111:row["preparation_margins_s"]={n:float(obs[101+i]) for i,n in enumerate(context.STROKE_MARGIN_NAMES)}
            if network.is_multinomial(params):
                row["active_context"]=[name for name,v in zip(context.FEATURE_NAMES,np.asarray(context.features(obs))) if v>.5]
        if controller_params is not None:
            from tennisrl.training import controller as controller_policy
            row["receiver_intent"]=controller_policy.LABELS[int(intent)]
            row["receiver_intent_probs"]=controller_probs
            row["receiver_contact_speed_mps"]=float(jnp.linalg.norm(next_state.velocities[1-hitter])) if info.contact else None
            row["receiver_contact_depth_delta_m"]=float((next_state.positions[1-hitter,0]-state.positions[1-hitter,0])*(1-2*hitter)) if info.contact else None
        shots.append(row)
        if not info.launched:
            frames.append(_frame(state.ball,state.positions,state.velocities,next_state.fatigue,
                                 start,n,hitter,state.incoming_bounces,row["reason"]))
        else:
            if defense_diagnostics or controller_params is not None:
                result,trace,forecast,wait,motor_wait,peak,diagnostics=jax.device_get(record_exchange_diagnostic(k2,state,action,profiles,world,intent))
            else:
                result,trace=jax.device_get(record_exchange(k2,state,action,profiles,world))
            # Compare recorded final state's physical fields with original transition.
            for name in ("ball","positions","velocities","fatigue","readiness"):
                np.testing.assert_allclose(getattr(result,name),np.asarray(getattr(next_state,name)),
                                           rtol=2e-5,atol=2e-3,err_msg=f"Replay mismatch: {name}")
            if bool(result.contact)!=bool(info.contact) or not np.isclose(result.time,info.duration,atol=1e-5):
                raise RuntimeError("Replay contact or elapsed time differs")
            count=int(result.steps)
            if count!=int(info.physics_steps):
                raise RuntimeError("Replay integration-step count differs")
            indices=set(range(0,count+1,frame_stride));indices.add(count)
            footwork_events={}
            mode=int(world.footwork_experiment)
            if mode in (1,2,4,6,7) and count>0:
                tt0=np.asarray(trace.time[:count+1]);vv0=np.asarray(trace.velocities[:count+1])
                delta=np.linalg.norm(np.diff(vv0,axis=0),axis=-1)
                for k in range(1,count+1):
                    events=[]
                    # Identify only actual velocity jumps at the explicitly
                    # modeled event clocks; boundary clamps are not plants.
                    r=1-hitter
                    enabled_r=int(world.footwork_side) in (-1,r)
                    enabled_h=int(world.footwork_side) in (-1,hitter)
                    if enabled_r and mode in (1,6,7) and tt0[k-1]<float(motor_wait)<=tt0[k]+1e-7 and delta[k-1,r]>.04:
                        events.append((r,"Split-step impulse"))
                    if enabled_h and mode in (2,4,6) and k==1 and delta[k-1,hitter]>.06:
                        events.append((hitter,"Post-hit foot plant"))
                    if events:
                        footwork_events[k]=[dict(player=int(p),kind=label,delta_v_mps=float(delta[k-1,p]),
                            before_mps=float(np.linalg.norm(vv0[k-1,p])),after_mps=float(np.linalg.norm(vv0[k,p]))) for p,label in events]
                        indices.update((k-1,k))
                row["footwork_events"]=[dict(time_s=float(tt0[k]),**ev) for k,ee in footwork_events.items() for ev in ee]
                row["footwork_experiment"]=mode
            if defense_diagnostics:
                gaps,margins,kinds_d,matched,ready,timing,active,readiness,available=diagnostics
                mask=np.asarray(active[:count+1])&np.isfinite(gaps[:count+1])
                nearest=int(np.argmin(np.where(mask,gaps[:count+1],np.inf))) if mask.any() else None
                if nearest is not None:indices.add(nearest)
                bad_timing=bool(np.any(active[:count+1]&ready[:count+1]&~timing[:count+1]))
                row["defense"]={"receiver":1-hitter,"forecast_found":bool(forecast.found),
                    "forecast_target":np.asarray(forecast.target).tolist(),"planned_time_s":float(forecast.planned_time),
                    "reaction_wait_s":float(wait),"min_shell_gap_m":float(gaps[nearest]) if nearest is not None else None,
                    "closest_time_s":float(trace.time[nearest]) if nearest is not None else None,
                    "ever_matched":bool(np.any(active[:count+1]&matched[:count+1])),
                    "ever_prepared":bool(np.any(active[:count+1]&ready[:count+1])),
                    "prepared_but_timing_blocked":bad_timing,
                    "max_receiver_speed_mph":float(np.max(np.linalg.norm(trace.velocities[:count+1,1-hitter],axis=-1))*2.23694),
                    "receiver_initial_position":np.asarray(trace.positions[0,1-hitter]).tolist()}
                if int(world.split_step_mode) in (1,2,4):
                    row["defense"]["split_step"]={
                        "landing_s":split_step.LANDING_S,"rise_s":split_step.RISE_S,
                        "duration_s":split_step.PULSE_S,"normal_excess_peak":split_step.EXCESS_NORMAL_PEAK,
                        "motor_wait_s":float(motor_wait),"peak_muscle_acceleration_mps2":float(peak),
                        "shoe_traction":float(world.shoe_traction),"mode":int(world.split_step_mode),
                        "stride_duration_s":split_step.STRIDE_DURATION_S if int(world.split_step_mode)==4 else split_step.PULSE_S,
                        "stride_hold_s":split_step.STRIDE_HOLD_S if int(world.split_step_mode)==4 else 0.,
                        "stride_decay_s":split_step.STRIDE_DECAY_S if int(world.split_step_mode)==4 else split_step.PULSE_S-split_step.RISE_S,
                        "stride_normal_excess":split_step.STRIDE_NORMAL_EXCESS if int(world.split_step_mode)==4 else 0.}
                elif int(world.split_step_mode)==3:
                    row["defense"]["motor_wait_s"]=float(motor_wait)
                tt=np.asarray(trace.time[:count+1]);vv=np.asarray(trace.velocities[:count+1,1-hitter]);xx=np.asarray(trace.positions[:count+1,1-hitter])
                row["defense"]["motion_samples"]=[]
                for q in (.14,.26,.40,.50,.70,1.0):
                    if q>tt[-1]:continue
                    vq=np.array([np.interp(q,tt,vv[:,j]) for j in range(2)])
                    xq=np.array([np.interp(q,tt,xx[:,j]) for j in range(2)])
                    row["defense"]["motion_samples"].append({"time_s":q,"speed_mph":float(np.linalg.norm(vq)*2.23694),"distance_m":float(np.linalg.norm(xq-xx[0]))})

            # Always retain exact bounce samples, and the preceding sample.
            for i in range(1,count+1):
                if trace.bounces[i]!=trace.bounces[i-1]:
                    indices.update((i-1,i))
            for i in sorted(indices):
                event=""
                if i==0:event="CONTACT"
                elif trace.bounces[i]!=trace.bounces[i-1]:event="BOUNCE"
                if i==count and next_state.done:event=row["reason"]
                frame=_frame(trace.ball[i],trace.positions[i],trace.velocities[i],trace.fatigue[i],
                                     float(next_state.elapsed) if i==count else start+float(trace.time[i]),n,hitter,trace.bounces[i],event)
                if i in footwork_events:frame["footwork_events"]=footwork_events[i]
                if i>0 and trace.bounces[i]!=trace.bounces[i-1]:
                    before=core.rk4(np.asarray(trace.ball[i-1],float),float(trace.time[i]-trace.time[i-1]),world.ball,world.air,np)
                    after=np.asarray(trace.ball[i],float)
                    frame['bounce_audit']={'pre_horizontal_mps':float(np.linalg.norm(before[3:5])),'post_horizontal_mps':float(np.linalg.norm(after[3:5])),
                        'pre_topspin_rpm':float(core.topspin_rpm(before,world.air,np)),'post_topspin_rpm':float(core.topspin_rpm(after,world.air,np)),
                        'pre_energy_j':float(core.kinetic_energy(before,world.ball,np)),'post_energy_j':float(core.kinetic_energy(after,world.ball,np))}
                if defense_diagnostics:
                    gap=float(gaps[i]);is_active=bool(active[i])
                    frame["defense"]={"active":is_active,"shell_gap_m":gap if is_active and np.isfinite(gap) else None,
                        "prep_margin_s":float(margins[i]) if is_active and np.isfinite(gap) else None,
                        "nearest_stroke":Stroke(int(kinds_d[i])).name.title(),
                        "matched":bool(matched[i]),"prepared":bool(ready[i]),"timing_allowed":bool(timing[i]),
                        "recovery_remaining_s":float(readiness[i]),"available_prep_s":float(available[i])}
                frames.append(frame)
        state=next_state
    # Enrich sampled frames with exact height-dependent shells and force
    # decomposition, not independent visualization guesses.
    for f in frames:
        b=np.asarray(f["ball"],float)
        g,drag,lift=core.acceleration_components(b,world.ball,world.air,np)
        f["topspin_rpm"]=float(core.topspin_rpm(b,world.air,np))
        f["down_g"]=float(-(g+drag+lift)[2]/world.air.gravity)
        f["magnus_down_g"]=float(-lift[2]/world.air.gravity)
        if world.strike_mode==1:
            f["zones"]=[]
            f["compact_zones"]=[]
            for i,p in enumerate(individuals):
                offsets,widths,depth,valid=strike_zone.geometry(b[2],p.body,np.asarray(f["fatigue"][i]),p.handedness,i,np,p.fatigue,world.ball.radius)
                f["zones"].append(dict(offsets=offsets.tolist(),widths=widths.tolist(),depth=float(depth),valid=valid.tolist()))
                compact=5 if f["bounces"]==0 else 2
                o,w,d,v=strike_zone.geometry(b[2],p.body,np.asarray(f["fatigue"][i]),p.handedness,i,np,p.fatigue,world.ball.radius,compact)
                f["compact_zones"].append(dict(offsets=o.tolist(),widths=w.tolist(),depth=float(d),valid=v.tolist()))
    profiles3d=[]
    for i,p in enumerate(individuals):
        slices=[]
        for z in np.linspace(world.ball.radius,p.body.height+p.body.overhead_clearance,48):
            offsets,widths,depth,valid=strike_zone.geometry(z,p.body,np.asarray(initial.fatigue[i]),p.handedness,i,np,p.fatigue,world.ball.radius)
            slices.append(dict(z=float(z),y=(offsets[:,1]*(1-2*i)).tolist(),widths=widths.tolist(),valid=valid.tolist()))
        profiles3d.append(slices)
    return dict(schema_version=2,strike_mode=int(world.strike_mode),zone_profiles=profiles3d,duration=float(state.elapsed)-float(initial.elapsed),
                start_time=float(initial.elapsed),winner=int(state.winner),
                reason=Reason(int(state.reason)).name,shots=shots,frames=frames,
                initial_fatigue=np.asarray(initial.fatigue).tolist(),
                final_fatigue=np.asarray(state.fatigue).tolist(),
                player_heights=np.asarray(profiles.body.height).tolist(),
                player_wingspans=np.asarray(profiles.body.wingspan).tolist(),
                player_shoulder_widths=np.asarray(profiles.body.shoulder_width).tolist(),
                forehand_preference=np.asarray(profiles.forehand_preference).tolist(),
                court={name:float(value) for name,value in world.court._asdict().items()},
                scope="Actual simulator integration samples; synthetic players, not professional tracking.")
