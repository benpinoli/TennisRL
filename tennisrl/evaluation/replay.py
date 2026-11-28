"""Record actual simulator substeps for playback, without changing training."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
from tennisrl.env.rally import step,prepare_attempt,simulate_exchange
from tennisrl.env.state import World,Reason,validate_state
from tennisrl.policies import grid
from tennisrl.players.profiles import Stroke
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


def record_point(key,state,profiles,kinds,bank,world=World(),greedy=False,frame_stride=4):
    """One fully simulated point with actual physics samples and action metadata.

    The same splitting convention as evaluation.policies.point is used.
    Every terminal decision is verified against ordinary step, so replay
    does not interpolate player paths or substitute a different simulator.
    """
    if frame_stride<1:
        raise ValueError("frame_stride must be positive")
    validate_state(state,profiles,world)
    frames=[];shots=[]
    initial=state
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
                frames.append(_frame(trace.ball[i],trace.positions[i],trace.velocities[i],trace.fatigue[i],
                                     start+trace.time[i],n,hitter,trace.bounces[i],event))
        state=next_state
    return dict(schema_version=1,duration=float(state.elapsed)-float(initial.elapsed),
                start_time=float(initial.elapsed),winner=int(state.winner),
                reason=Reason(int(state.reason)).name,shots=shots,frames=frames,
                initial_fatigue=np.asarray(initial.fatigue).tolist(),
                final_fatigue=np.asarray(state.fatigue).tolist(),
                player_heights=np.asarray(profiles.body.height).tolist(),
                player_wingspans=np.asarray(profiles.body.wingspan).tolist(),
                court={name:float(value) for name,value in world.court._asdict().items()},
                scope="Actual simulator integration samples; synthetic players, not professional tracking.")
