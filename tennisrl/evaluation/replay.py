"""Record actual simulator substeps for playback, without changing training."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
from tennisrl.env.rally import step,prepare_attempt,simulate_exchange
from tennisrl.env.state import World,Reason,validate_state,observe
from tennisrl.policies import grid,network,scripted,context
from tennisrl.players.profiles import Stroke
from tennisrl.players import strike_zone
from tennisrl.physics import core
from .policies import choose


@jax.jit
def record_exchange(key,state,action,profiles,world=World()):
    prepared,execution,_,flight_key=prepare_attempt(key,state,action,profiles,world)
    return simulate_exchange(execution.launch,prepared,state.hitter,profiles,
                             action.recovery*(1-2*state.hitter),world,flight_key,
                             record=True)


choose_jit=jax.jit(choose)
decode_jit=jax.jit(grid.decode)


def _frame(ball,positions,velocities,fatigue,time,shot,hitter,bounces,event=""):
    return dict(t=float(time),ball=np.asarray(ball).tolist(),
                players=np.asarray(positions).tolist(),velocity=np.asarray(velocities).tolist(),
                fatigue=np.asarray(fatigue).tolist(),shot=int(shot),hitter=int(hitter),
                bounces=int(bounces),event=event)


def record_point(key,state,profiles,kinds,bank,world=World(),greedy=False,frame_stride=None):
    """One fully simulated point with actual physics samples and action metadata.

    The same splitting convention as evaluation.policies.point is used.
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
        hitter=int(state.hitter)
        choice=choose_jit(k1,kinds[hitter],bank,state,profiles,world,greedy)
        action=decode_jit(choice,state,profiles)
        next_state,info=step(k2,state,action,profiles,world)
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
        shots.append(row)
        if not info.launched:
            frames.append(_frame(state.ball,state.positions,state.velocities,next_state.fatigue,
                                 start,n,hitter,state.incoming_bounces,row["reason"]))
        else:
            result,trace=record_exchange(k2,state,action,profiles,world)
            result,trace=jax.device_get((result,trace))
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
                if i>0 and trace.bounces[i]!=trace.bounces[i-1]:
                    before=core.rk4(np.asarray(trace.ball[i-1],float),float(trace.time[i]-trace.time[i-1]),world.ball,world.air,np)
                    after=np.asarray(trace.ball[i],float)
                    frame['bounce_audit']={'pre_horizontal_mps':float(np.linalg.norm(before[3:5])),'post_horizontal_mps':float(np.linalg.norm(after[3:5])),
                        'pre_topspin_rpm':float(core.topspin_rpm(before,world.air,np)),'post_topspin_rpm':float(core.topspin_rpm(after,world.air,np)),
                        'pre_energy_j':float(core.kinetic_energy(before,world.ball,np)),'post_energy_j':float(core.kinetic_energy(after,world.ball,np))}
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
