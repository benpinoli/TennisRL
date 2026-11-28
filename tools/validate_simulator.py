"""Paired numerical and controller-sensitivity checks over held-out points."""
import argparse
import json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from tennisrl.env.state import World,observe
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.evaluation.policies import batch_points
from tennisrl.evaluation.statistics import paired_action_difference
from tennisrl.policies import network,scripted
from tennisrl.training.checkpoint import load_policy
from tools.benchmark_rally import profile_pairs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--points",type=int,default=128)
    p.add_argument("--seed",type=int,default=9151)
    p.add_argument("--coverage",action="store_true")
    p.add_argument("--model",type=Path)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    if args.points<1:p.error("positive points required")
    base=World()
    profiles=profile_pairs(args.seed+1000,args.points)
    keys=jax.random.split(jax.random.key(args.seed),3)
    states=sample_batch(jax.random.split(keys[0],args.points),profiles,base,coverage=int(args.coverage))
    s0=jax.tree.map(lambda x:x[0],states);p0=jax.tree.map(lambda x:x[0],profiles)
    dim=observe(s0,p0,s0.hitter,world=base).shape[0]
    if args.model:
        params,_=load_policy(args.model)
        policy=scripted.N_BASELINES
    else:
        params=network.initialize(keys[1],dim,32)
        policy=int(scripted.Baseline.SAFE)
    bank=network.bank_from(params,1)
    kinds=jnp.tile(jnp.array([policy,int(scripted.Baseline.DEEP)],jnp.int32),(args.points,1))
    run_keys=jax.random.split(keys[2],args.points)
    variants={"margin_120":base,"margin_240":base._replace(dt=1/240),
              "margin_60":base._replace(dt=1/60),"earliest_120":base._replace(intercept_mode=0)}
    raw={};report={}
    for name,world in variants.items():
        r=jax.device_get(batch_points(run_keys,states,profiles,kinds,bank,world))
        raw[name]=r
        winner=r.state.winner
        report[name]=dict(side0_win_rate=float((winner==0).sum()/max(1,(winner>=0).sum())),
                          unresolved=int((winner<0).sum()),mean_attempts=float(r.shot_attempts.mean()),
                          terminal_reasons={str(i):int((r.state.reason==i).sum()) for i in range(8)})
    for name,r in raw.items():
        if name=="margin_120":continue
        ref=raw["margin_120"]
        report[name]["winner_agreement"]=float((r.state.winner==ref.state.winner).mean())
        report[name]["reason_agreement"]=float((r.state.reason==ref.state.reason).mean())
        report[name]["paired_win_difference"]=paired_action_difference(r.state.winner,ref.state.winner,0)
    result=dict(seed=args.seed,points=args.points,coverage=args.coverage,model=str(args.model),
                variants=report,warning="Discrete contacts and shot errors can change individual trajectories even at convergent timesteps; paired aggregate sensitivity matters.")
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
