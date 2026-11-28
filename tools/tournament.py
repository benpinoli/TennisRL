"""Paired, role-balanced tournament on held-out contact states and players."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import jax
import jax.numpy as jnp
from tennisrl.env.state import World,observe
from tennisrl.physics import HARD,CLAY,GRASS,Atmosphere
from tennisrl.policies import network,scripted
from tennisrl.training.checkpoint import load_policy
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.evaluation.policies import batch_points
from tennisrl.evaluation.statistics import paired_role_score
from tools.benchmark_rally import profile_pairs


def read_models(args,obs_dim):
    labels=[];models=[]
    for spec in args:
        if "=" not in spec:
            raise ValueError("Use LABEL=CHECKPOINT")
        label,path=spec.split("=",1)
        params,meta=load_policy(path)
        if params.w1.shape[0]!=obs_dim:
            raise ValueError(f"{label} observation dimension mismatch")
        labels.append(label);models.append(params)
    if not models:
        models=[network.initialize(jax.random.key(0),obs_dim,32)]
    try:
        bank=jax.tree.map(lambda *x:jnp.stack(x),*models)
    except ValueError as exc:
        raise ValueError("All learned models in one tournament must have matching architecture") from exc
    return labels,bank


def run_pair(a,b,keys,states,profiles,bank,world,greedy=False):
    n=len(keys)
    def play(i,j):
        kinds=jnp.tile(jnp.array([i,j],jnp.int32),(n,1))
        result=batch_points(keys,states,profiles,kinds,bank,world,greedy)
        return jax.device_get(result)
    ab=play(a,b)
    ba=play(b,a)
    score=paired_role_score(ab.state.winner,ba.state.winner,seed=815)
    score.update(mean_attempts=float(np.concatenate((ab.shot_attempts,ba.shot_attempts)).mean()),
                 terminal_reasons={str(i):int((ab.state.reason==i).sum()+(ba.state.reason==i).sum()) for i in range(8)})
    return score


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--points",type=int,default=256,help="Base snapshots; both roles are evaluated")
    p.add_argument("--seed",type=int,default=9001)
    p.add_argument("--baselines",default="safe,deep,angle,adaptive,random")
    p.add_argument("--model",action="append",default=[])
    p.add_argument("--greedy",action="store_true")
    p.add_argument("--only-learned",action="store_true",help="Skip baseline-baseline pairings")
    p.add_argument("--coverage",action="store_true",help="Broader low/high/wide/fast contact-state prior")
    p.add_argument("--fatigue-min",type=float,default=0.)
    p.add_argument("--fatigue-max",type=float,default=.8)
    p.add_argument("--surface",choices=["hard","clay","grass"],default="hard")
    p.add_argument("--wind",type=float,nargs=3,default=(0.,0.,0.))
    p.add_argument("--dt",type=float,default=1/120)
    p.add_argument("--max-shots",type=int,default=32)
    p.add_argument("--noise",type=float,default=1.)
    p.add_argument("--controller",choices=["earliest","margin"],default="margin")
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    if args.points<1 or args.max_shots<1 or args.dt<=0 or not 0<=args.fatigue_min<=args.fatigue_max<=1:
        p.error("invalid benchmark parameters")
    baseline_labels=[s.strip().lower() for s in args.baselines.split(",") if s.strip()]
    baseline_ids=[int(scripted.Baseline[s.upper()]) for s in baseline_labels]
    world=World(air=Atmosphere(wind=tuple(args.wind)),surface={"hard":HARD,"clay":CLAY,"grass":GRASS}[args.surface],
                max_shots=args.max_shots,dt=args.dt,noise_scale=args.noise,intercept_mode=int(args.controller=="margin"))
    profiles=profile_pairs(args.seed+1000,args.points)
    keys=jax.random.split(jax.random.key(args.seed),args.points*2).reshape(2,args.points)
    states=sample_batch(keys[0],profiles,world,args.fatigue_min,args.fatigue_max,int(args.coverage))
    example=jax.tree.map(lambda x:x[0],states);profile=jax.tree.map(lambda x:x[0],profiles)
    dim=observe(example,profile,example.hitter,world=world).shape[0]
    learned_labels,bank=read_models(args.model,dim)
    labels=baseline_labels+learned_labels
    ids=baseline_ids+list(range(scripted.N_BASELINES,scripted.N_BASELINES+len(learned_labels)))
    if len(set(labels))!=len(labels):
        p.error("unique policy labels required")
    matrix=[[None for _ in labels] for _ in labels]
    details={}
    start=time.perf_counter()
    for i in range(len(labels)):
        matrix[i][i]=.5
        for j in range(i+1,len(labels)):
            if args.only_learned and ids[i]<scripted.N_BASELINES and ids[j]<scripted.N_BASELINES:
                continue
            score=run_pair(ids[i],ids[j],keys[1],states,profiles,bank,world,args.greedy)
            value=score["win_rate"]
            matrix[i][j]=value;matrix[j][i]=None if value is None else 1-value
            details[f"{labels[i]}__{labels[j]}"]=score
            print(json.dumps({"policy_a":labels[i],"policy_b":labels[j],**score}),flush=True)
    payload=dict(policies=labels,win_rate_matrix=matrix,details=details,seed=args.seed,
                 base_snapshots=args.points,role_balanced=True,greedy=args.greedy,surface=args.surface,
                 fatigue_range=[args.fatigue_min,args.fatigue_max],noise=args.noise,dt=args.dt,
                 max_shots=args.max_shots,controller=args.controller,coverage=args.coverage,device=str(jax.devices()[0]),seconds=time.perf_counter()-start,
                 checkpoint_labels=args.model)
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(payload,indent=2)+"\n")
    print(json.dumps(payload,indent=2))


if __name__=="__main__":
    main()
