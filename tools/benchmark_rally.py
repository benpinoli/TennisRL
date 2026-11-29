"""Benchmark and summarize complete rally simulations on the active device."""
import argparse
import json
import time
import numpy as np
import jax
import jax.numpy as jnp
from tennisrl.env.state import World,Reason,stack_profiles
from tennisrl.players.profiles import sample_population
from tennisrl.policies.scripted import Baseline
from tennisrl.evaluation.rollout import sample_batch,baseline_batch


def profile_pairs(seed,batch):
    # Independently sampled capabilities; indices are independent of court side.
    _,population=sample_population(seed,batch*2)
    return stack_profiles(*[stack_profiles(population[2*i],population[2*i+1]) for i in range(batch)])


def summarize(result,elapsed):
    reason=np.asarray(result.state.reason)
    winner=np.asarray(result.state.winner)
    attempts=int(np.asarray(result.shot_attempts).sum())
    launches=int(np.asarray(result.launches).sum())
    contacts=int(np.asarray(result.contacts).sum())
    shots=np.asarray(result.shot_attempts)
    return dict(points=len(reason),attempted_shots=attempts,attempted_shots_per_sec=attempts/elapsed,
                points_per_sec=len(reason)/elapsed,mean_rally_attempts=float(shots.mean()),
                median_rally_attempts=float(np.median(shots)),
                rally_p90=float(np.quantile(shots,.9)),
                launch_fraction=launches/max(1,attempts),return_fraction=contacts/max(1,launches),
                win_side_0=float((winner==0).mean()),win_side_1=float((winner==1).mean()),
                unresolved=float((winner<0).mean()),
                terminal_reasons={i.name:int((reason==i).sum()) for i in Reason},
                mean_launch_speed_mps=float(np.asarray(result.total_launch_speed).sum()/max(1,launches)),
                speed_limit_fraction=float(np.asarray(result.speed_limited).sum()/max(1,attempts)),
                mean_fatigue_change=(np.asarray(result.state.fatigue)-np.asarray(result.initial_fatigue)).mean(axis=(0,1)).tolist())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch",type=int,default=64)
    parser.add_argument("--repeats",type=int,default=3)
    parser.add_argument("--seed",type=int,default=17)
    parser.add_argument("--max-shots",type=int,default=24)
    parser.add_argument("--dt",type=float,default=1/120)
    parser.add_argument("--coverage",action="store_true",help="Broader low/high/wide/fast contact-state prior")
    parser.add_argument("--fatigue-min",type=float,default=0.)
    parser.add_argument("--fatigue-max",type=float,default=.8)
    parser.add_argument("--noise",type=float,default=1.)
    parser.add_argument("--controller",choices=["earliest","margin","flexibility"],default="flexibility")
    parser.add_argument("--policy-a",choices=[i.name.lower() for i in Baseline],default="safe")
    parser.add_argument("--policy-b",choices=[i.name.lower() for i in Baseline],default="adaptive")
    args=parser.parse_args()
    if min(args.batch,args.repeats,args.max_shots)<=0 or args.dt<=0 or not 0<=args.fatigue_min<=args.fatigue_max<=1:
        parser.error("invalid benchmark parameters")
    world=World(dt=args.dt,max_shots=args.max_shots,noise_scale=args.noise,intercept_mode={"earliest":0,"margin":1,"flexibility":2}[args.controller])
    profiles=profile_pairs(args.seed,args.batch)
    keys=jax.random.split(jax.random.key(args.seed),args.batch*2).reshape(2,args.batch)
    states=sample_batch(keys[0],profiles,world,args.fatigue_min,args.fatigue_max,int(args.coverage))
    kinds=jnp.tile(jnp.array([Baseline[args.policy_a.upper()],Baseline[args.policy_b.upper()]],jnp.int32),(args.batch,1))
    start=time.perf_counter()
    result=baseline_batch(keys[1],states,profiles,kinds,world)
    jax.block_until_ready(result)
    compile_time=time.perf_counter()-start
    times=[]
    for _ in range(args.repeats):
        start=time.perf_counter()
        result=baseline_batch(keys[1],states,profiles,kinds,world)
        jax.block_until_ready(result)
        times.append(time.perf_counter()-start)
    median=float(np.median(times))
    stats=summarize(result,median)
    stats.update(device=str(jax.devices()[0]),jax_version=jax.__version__,seed=args.seed,
                 policy_a=args.policy_a,policy_b=args.policy_b,dt=args.dt,controller=args.controller,coverage=args.coverage,
                 warmup_compile_seconds=compile_time,median_seconds=median)
    print(json.dumps(stats,indent=2))


if __name__=="__main__":
    main()
