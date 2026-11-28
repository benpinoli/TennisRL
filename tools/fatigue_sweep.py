"""Paired tactical intervention across independent fatigue dimensions."""
import argparse
import json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from tennisrl.env.state import World,stack_profiles,observe,validate_state
from tennisrl.env.snapshot import read,to_dict
from tennisrl.players.profiles import default_profile
from tennisrl.policies import network,scripted
from tennisrl.training.checkpoint import load_policy
from tennisrl.evaluation.counterfactual import evaluate_action
from tennisrl.evaluation.statistics import paired_action_difference
from tools.counterfactual import default_actions,summarize,action_dict


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot",type=Path,default=Path("examples/contact_snapshot.json"))
    p.add_argument("--replicates",type=int,default=128)
    p.add_argument("--seed",type=int,default=772)
    p.add_argument("--low",type=float,default=.1)
    p.add_argument("--high",type=float,default=.8)
    p.add_argument("--side",choices=["hitter","opponent"],default="hitter")
    p.add_argument("--baseline",choices=[i.name.lower() for i in scripted.Baseline],default="safe")
    p.add_argument("--model",type=Path)
    p.add_argument("--controller",choices=["earliest","margin"],default="margin")
    p.add_argument("--actions",default="safe_center,deep_away,short_angle,drop,slice")
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    if args.replicates<1 or not 0<=args.low<=args.high<=1:
        p.error("invalid fatigue level or replicates")
    profiles=stack_profiles(default_profile(),default_profile())
    world=World(intercept_mode=int(args.controller=="margin"))
    state=read(args.snapshot,profiles,world)
    hitter=int(state.hitter)
    changed=hitter if args.side=="hitter" else 1-hitter
    dim=observe(state,profiles,state.hitter,world=world).shape[0]
    if args.model:
        params,_=load_policy(args.model)
        policy=scripted.N_BASELINES
    else:
        params=network.initialize(jax.random.key(2),dim,32)
        policy=int(scripted.Baseline[args.baseline.upper()])
    bank=network.bank_from(params,1)
    kinds=jnp.full(2,policy,jnp.int32)
    keys=jax.random.split(jax.random.key(args.seed),args.replicates)
    labels=args.actions.split(",")
    actions=dict(default_actions(state,profiles))
    if any(x not in actions for x in labels):
        p.error("unknown action name")
    low=np.full(4,args.low,np.float32)
    scenarios={"fresh":low,"all_high":np.full(4,args.high,np.float32)}
    for i,name in enumerate(["legs","upper_body","coordination","endurance"]):
        v=low.copy();v[i]=args.high;scenarios[name+"_high"]=v
    report={};fresh={}
    for name,levels in scenarios.items():
        current=state._replace(fatigue=state.fatigue.at[changed].set(jnp.asarray(levels)))
        try:
            validate_state(current,profiles,world)
        except ValueError as exc:
            report[name]={"invalid_snapshot":str(exc),"fatigue":levels.tolist()}
            continue
        rows=[]
        for label in labels:
            result=jax.device_get(evaluate_action(keys,current,actions[label],profiles,kinds,bank,world))
            stats=summarize(result,hitter)
            if name=="fresh":
                fresh[label]=result.winner
            else:
                stats["difference_vs_fresh"]=paired_action_difference(result.winner,fresh[label],hitter)
            rows.append(dict(action=label,**stats))
        rows.sort(key=lambda x:-1 if x["win_probability"] is None else x["win_probability"],reverse=True)
        report[name]=dict(fatigue=levels.tolist(),results=rows)
        print(json.dumps({"scenario":name,"fatigue":levels.tolist(),"results":[(r["action"],r["win_probability"]) for r in rows]}),flush=True)
    payload=dict(snapshot=to_dict(state),changed_player=changed,side=args.side,seed=args.seed,controller=args.controller,
                 replicates=args.replicates,actions={label:action_dict(actions[label]) for label in labels},
                 scenarios=report,scope="Synthetic controlled fatigue sensitivity, not empirical player advice.")
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(payload,indent=2)+"\n")
    print(json.dumps(payload,indent=2))


if __name__=="__main__":
    main()
