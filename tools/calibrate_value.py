"""Critic probability calibration against an explicitly chosen held-out opponent distribution."""
import argparse
import json
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from tennisrl.env.state import World,observe
from tennisrl.physics import HARD,CLAY,GRASS
from tennisrl.policies import network,scripted
from tennisrl.training.checkpoint import load_policy
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.evaluation.policies import batch_points
from tennisrl.evaluation.statistics import calibration_metrics
from tools.benchmark_rally import profile_pairs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("--snapshots",type=int,default=128)
    parser.add_argument("--replicates",type=int,default=4)
    parser.add_argument("--seed",type=int,default=9221)
    parser.add_argument("--controller",choices=["earliest","margin"],default="margin")
    parser.add_argument("--surface",choices=["hard","clay","grass"],default="hard")
    parser.add_argument("--coverage",action="store_true")
    parser.add_argument("--opponent",choices=["mixture",*([x.name.lower() for x in scripted.Baseline])],default="mixture")
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    if min(args.snapshots,args.replicates)<1:
        parser.error("positive snapshot and replica counts required")
    world=World(surface={"hard":HARD,"clay":CLAY,"grass":GRASS}[args.surface],
                intercept_mode=int(args.controller=="margin"))
    params,meta=load_policy(args.checkpoint)
    bank=network.bank_from(params,1)
    profiles=profile_pairs(args.seed+1000,args.snapshots)
    keys=jax.random.split(jax.random.key(args.seed),4)
    states=sample_batch(jax.random.split(keys[0],args.snapshots),profiles,world,coverage=int(args.coverage))
    obs=jax.vmap(lambda s,p:observe(s,p,s.hitter,world=world))(states,profiles)
    _,value=network.forward(params,obs)
    predicted=(value+1)/2
    # Model takes the initial hitter role in every snapshot. Repeat each
    # independent state with independent rollout keys/opponent draws.
    repeat=lambda x:jnp.repeat(x,args.replicates,axis=0)
    rs=jax.tree.map(repeat,states);rp=jax.tree.map(repeat,profiles)
    n=args.snapshots*args.replicates
    opponents=(jax.random.randint(keys[1],(n,),0,scripted.N_BASELINES-1,dtype=jnp.int32)
               if args.opponent=="mixture" else jnp.full(n,int(scripted.Baseline[args.opponent.upper()]),jnp.int32))
    kinds=jnp.stack((jnp.where(rs.hitter==0,scripted.N_BASELINES,opponents),
                     jnp.where(rs.hitter==1,scripted.N_BASELINES,opponents)),axis=1)
    result=batch_points(jax.random.split(keys[2],n),rs,rp,kinds,bank,world)
    winners=np.asarray(result.state.winner)
    hitter=np.asarray(rs.hitter)
    p=np.asarray(repeat(predicted));decided=winners>=0
    stats=calibration_metrics(p[decided],(winners[decided]==hitter[decided]).astype(float))
    payload=dict(stats=stats,snapshots=args.snapshots,replicates_per_snapshot=args.replicates,
                 unresolved=int((~decided).sum()),controller=args.controller,surface=args.surface,
                 coverage=args.coverage,seed=args.seed,opponent=args.opponent,
                 checkpoint=str(args.checkpoint),checkpoint_update=meta.get("update"),
                 warning="Critic was trained against a changing opponent mixture; this is a diagnostic under the selected held-out distribution, not a real-world calibrated probability.")
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(payload,indent=2)+"\n")
    print(json.dumps(payload,indent=2))


if __name__=="__main__":
    main()
