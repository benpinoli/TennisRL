"""Read-only replay sensitivity to motor-onset delay, turn rate and acceleration."""
import argparse,json
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from tennisrl.env.state import World,get_profile,observe
from tennisrl.env.rally import prepare_attempt,simulate_exchange,_receiver_window,forecast_intercept
from tennisrl.training.checkpoint import load_policy
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.policies import network,grid
from tools.benchmark_rally import profile_pairs

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--seed",type=int,default=74129)
    parser.add_argument("--pool",type=int,default=512)
    parser.add_argument("--candidate",type=int,default=264,help="One-based candidate index")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if not 1<=args.candidate<=args.pool:parser.error("candidate outside pool")
    params,meta=load_policy(args.model)
    world=World(max_shots=24,lateral_noise_model=int(meta["config"].get("geometry_version",7)>=8))
    profiles=profile_pairs(args.seed+1000,args.pool)
    k1,k2=jax.random.split(jax.random.key(args.seed))
    states=sample_batch(jax.random.split(k1,args.pool),profiles,world,.05,.65,1)
    keys=jax.random.split(k2,args.pool);i=args.candidate-1
    p=jax.tree.map(lambda x:x[i],profiles);s=jax.tree.map(lambda x:x[i],states)
    _,ka,kb=jax.random.split(keys[i],3)
    choice=grid.sample_logits(ka,network.forward(params,observe(s,p,s.hitter,world=world))[0],False,params.action_w)[0]
    a=grid.decode(choice,s,p)
    prepared,e,valid,flightkey=prepare_attempt(kb,s,a,p,world)
    if not bool(valid&~e.missed):raise ValueError("Selected first shot did not launch")
    receiver=1-s.hitter
    rp=get_profile(p,receiver);body,wait,_=_receiver_window(rp,prepared.fatigue[receiver],prepared.readiness[receiver])
    @jax.jit
    def run(reaction_scale,turn_scale,accel_scale):
        pp=p._replace(body=p.body._replace(turn_rate=p.body.turn_rate.at[receiver].multiply(turn_scale),
                                          acceleration=p.body.acceleration.at[receiver].multiply(accel_scale)))
        delay=jnp.where(reaction_scale==1.,-1.,wait*reaction_scale)
        result=simulate_exchange(e.launch,prepared,s.hitter,pp,a.recovery*(1-2*s.hitter),world,flightkey,reaction_remaining=delay)
        forecast=forecast_intercept(e.launch,prepared,receiver,get_profile(pp,receiver),world,reaction_remaining=delay)
        return result,forecast
    results=[]
    for name,rs,ts,ac in [('baseline',1.,1.,1.),('earlier_motor_onset',.564,1.,1.),
                           ('quicker_redirection',1.,2.,1.),('earlier_and_quicker',.564,2.,1.),
                           ('higher_acceleration_sensitivity',1.,1.,1.2)]:
        result,f=jax.device_get(run(jnp.float32(rs),jnp.float32(ts),jnp.float32(ac)))
        row={'variant':name,'reaction_scale':rs,'turn_scale':ts,'acceleration_scale':ac,
             'contact':bool(result.contact),'reason':int(result.reason),'time_s':float(result.time),
             'forecast_found':bool(f.found),'planned_time_s':float(f.planned_time),'target':np.asarray(f.target).tolist()}
        results.append(row);print(row,flush=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps({'scope':'One curated case, same initial state, launch and random perception; artificial sensitivity settings, not calibrated split-step mechanics.',
        'checkpoint_points':meta['cumulative_points'],'seed':args.seed,'pool':args.pool,'candidate':args.candidate,
        'baseline_wait_s':float(wait),'baseline_acceleration_mps2':float(body.acceleration),
        'baseline_turn_rate_radps':float(body.turn_rate),'results':results},indent=2)+'\n')
if __name__=='__main__':main()
