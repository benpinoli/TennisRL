"""Matched native V9 vs no-split traces of the first shots in the V9 replay."""
import argparse,json
from pathlib import Path
import jax,jax.numpy as jnp
import numpy as np
from tennisrl.env.state import World,observe,get_profile
from tennisrl.env.rally import prepare_attempt,simulate_exchange,forecast_intercept,_receiver_window
from tennisrl.players import split_step
from tennisrl.players.fatigue import effective_fatigue
from tennisrl.training.checkpoint import load_policy
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.policies import network,grid
from tools.benchmark_rally import profile_pairs

@jax.jit
def trace_shot(key,state,profiles,params,world,mode):
    _,ka,kb=jax.random.split(key,3)
    choice=grid.sample_logits(ka,network.forward(params,observe(state,profiles,state.hitter,world=world))[0],False,params.action_w)[0]
    action=grid.decode(choice,state,profiles)
    prepared,e,valid,flightkey=prepare_attempt(kb,state,action,profiles,world)
    receiver=1-state.hitter;rp=get_profile(profiles,receiver)
    w=world._replace(split_step_mode=mode)
    result,trace=simulate_exchange(e.launch,prepared,state.hitter,profiles,
                                  action.recovery*(1-2*state.hitter),w,flightkey,record=True)
    forecast=forecast_intercept(e.launch,prepared,receiver,rp,w)
    rb,wait,_=_receiver_window(rp,prepared.fatigue[receiver],prepared.readiness[receiver])
    motor=split_step.motor_wait(rb.reaction_time*(1-rp.anticipation),prepared.readiness[receiver],mode,jnp)
    peak=split_step.shared_peak(rb.mass,effective_fatigue(prepared.fatigue[receiver],rp.fatigue,jnp),jnp)
    return result,trace,forecast,motor,rb.acceleration,peak,e.launch,receiver

def summarize(data):
    result,trace,forecast,motor,acc,peak,launch,receiver=data;n=int(result.steps)+1;r=int(receiver)
    t=np.asarray(trace.time[:n]);v=np.asarray(trace.velocities[:n,r]);p=np.asarray(trace.positions[:n,r])
    velocity=np.linalg.norm(v,axis=1);dt=np.diff(t);dv=np.diff(v,axis=0)
    a=np.linalg.norm(dv,axis=1)/np.maximum(dt,1e-8)
    # No need to extrapolate at an ended flight.
    rows=[]
    for q in [0.,.14,.164,.26,.35,.50,.70,1.]:
        if q>t[-1]:continue
        vv=np.array([np.interp(q,t,v[:,i]) for i in range(2)]);xx=np.array([np.interp(q,t,p[:,i]) for i in range(2)])
        rows.append(dict(t=q,speed_mph=float(np.linalg.norm(vv)*2.23694),displacement_m=float(np.linalg.norm(xx-p[0])),velocity_mps=vv.tolist()))
    mask=(t[1:]>=.14)&(t[1:]<=.26)&(dt>1e-6)
    return dict(launched_mph=float(np.linalg.norm(launch[3:6])*2.23694),contact=bool(result.contact),
                duration_s=float(result.time),motor_wait_s=float(motor),running_acceleration_mps2=float(acc),
                muscle_peak_mps2=float(peak),pulse_peak_actual_acceleration_mps2=float(a[mask].max()) if mask.any() else None,
                forecast_found=bool(forecast.found),forecast_target=np.asarray(forecast.target).tolist(),samples=rows)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=85319);p.add_argument('--n',type=int,default=512);p.add_argument('--candidates',type=int,nargs='+',default=[180,428,492,429,121]);a=p.parse_args()
    params,meta=load_policy(a.model);world=World(max_shots=24,split_step_mode=1)
    profiles=profile_pairs(a.seed+1000,a.n);k1,k2=jax.random.split(jax.random.key(a.seed))
    states=sample_batch(jax.random.split(k1,a.n),profiles,world,.05,.65,1);keys=jax.random.split(k2,a.n)
    results=[]
    for idx in a.candidates:
        i=idx-1;s=jax.tree.map(lambda x:x[i],states);pr=jax.tree.map(lambda x:x[i],profiles)
        row={'candidate':idx,'modes':{}}
        for mode in (0,1):
            data=jax.device_get(trace_shot(keys[i],s,pr,params,world,jnp.int32(mode)))
            row['modes'][str(mode)]=summarize(data)
        results.append(row);print(idx,row['modes']['0']['contact'],row['modes']['1']['contact'],flush=True)
    a.out.write_text(json.dumps({'checkpoint_points':meta['cumulative_points'],'seed':a.seed,'scope':'Same initial state, intended action, actual launch and perception key, different receiver motor/forecast model. Selected examples, not population inference.','results':results},indent=2)+'\n')
if __name__=='__main__':main()
