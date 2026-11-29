"""Inspect and edit contextual multinomial probabilities at a contact state."""
import argparse
import json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from tennisrl.env.state import World,stack_profiles,observe,validate_state
from tennisrl.env.snapshot import read
from tennisrl.players.profiles import default_profile
from tennisrl.policies import grid,network,context,scripted
from tennisrl.training.checkpoint import load_policy
from tennisrl.evaluation.policies import batch_points
from tennisrl.evaluation.statistics import paired_action_difference

HEADS=("depth","lateral","pace","spin","stroke","recovery_depth","recovery_lateral")
CHOICES=(("short 3.2m","mid 5.8m","deep 8.2m","baseline 10.4m"),
         ("far right -3.35m","right -1.7m","center","left 1.7m","far left 3.35m"),
         ("22%","48%","74%","95%"),
         ("flat","moderate topspin","heavy topspin","backspin","left sidespin","right sidespin"),
         ("auto FH/BH","slice","drop","lob","defensive flick","volley","half volley","overhead"),
         ("net -4.8m","midcourt -8m","baseline -10.5m","deep -12.2m"),
         ("right -2.7m","center","left 2.7m"))


def probabilities(params,obs):
    logits,value=network.forward(params,obs)
    groups={}
    prefix=grid.sample_logits(jax.random.key(0),logits,True,params.action_w)[0]
    conditional=grid.conditional_logps(logits,prefix,params.action_w)
    for i,head in enumerate(HEADS):
        p=np.asarray(jnp.exp(conditional[i]))
        groups[head]={name:float(v) for name,v in zip(CHOICES[i],p)}
    return groups,float((value+1)/2)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("--snapshot",type=Path,default=Path("examples/contact_snapshot.json"))
    p.add_argument("--opponent-y",type=float,help="Override opponent lateral position (world m)")
    p.add_argument("--shift",help="HEAD:INDEX:LOGIT_DELTA (index zero-based)")
    p.add_argument("--feature",help="Apply shift only when this named context feature is active")
    p.add_argument("--replicates",type=int,default=128)
    p.add_argument("--opponent",choices=[i.name.lower() for i in scripted.Baseline],default="safe")
    p.add_argument("--seed",type=int,default=88)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    profiles=stack_profiles(default_profile(),default_profile())
    world=World()
    state=read(args.snapshot,profiles,world)
    hitter=int(state.hitter)
    if args.opponent_y is not None:
        state=state._replace(positions=state.positions.at[1-hitter,1].set(args.opponent_y))
    validate_state(state,profiles,world)
    params,meta=load_policy(args.checkpoint)
    if not network.is_multinomial(params):
        p.error("Use a contextual multinomial checkpoint")
    obs=observe(state,profiles,state.hitter,world=world)
    f=np.asarray(context.features(obs))
    active=[name for name,v in zip(context.FEATURE_NAMES,f) if abs(v)>1e-6]
    original,value=probabilities(params,obs)
    payload=dict(active_features=active,probabilities=original,critic_estimate=value,
                 probability_scope="Conditional on preceding greedily selected action heads; not marginal probabilities",target_frame="hitter-centric (positive x to opponent)",model=str(args.checkpoint))
    # List actual coefficients for every named active context and head.
    weights=np.asarray(params.actor_w)
    payload["logit_contributions"]={name:(weights[i]*f[i]).tolist() for i,name in enumerate(context.FEATURE_NAMES[:len(f)]) if abs(f[i])>1e-6}
    if obs.shape[-1]>=111:payload["preparation_margins_s"]={name:float(obs[101+i]) for i,name in enumerate(context.STROKE_MARGIN_NAMES)}
    payload["intercept_logits"]=np.asarray(params.actor_b).tolist()
    if args.shift:
        try:
            head,index,delta=args.shift.split(":")
            i=HEADS.index(head);idx=int(index);delta=float(delta)
            if not 0<=idx<grid.SIZES[i] or not np.isfinite(delta):raise ValueError()
            column=grid.OFFSETS[i]+idx
            if args.feature:
                row=context.FEATURE_NAMES.index(args.feature)
                edited=params._replace(actor_w=params.actor_w.at[row,column].add(delta))
            else:
                edited=params._replace(actor_b=params.actor_b.at[column].add(delta))
        except ValueError:
            p.error("invalid shift or feature name")
        new,newvalue=probabilities(edited,obs)
        payload["edited_probabilities"]=new
        payload["shift"]={"head":head,"choice":CHOICES[i][idx],"delta":delta,"feature":args.feature}
        n=args.replicates
        if n<1:p.error("positive replicas required")
        repeated=lambda x:jnp.repeat(x[None],n,axis=0)
        states=jax.tree.map(repeated,state);pairs=jax.tree.map(repeated,profiles)
        bank=jax.tree.map(lambda a,b:jnp.stack((a,b)),params,edited)
        keys=jax.random.split(jax.random.key(args.seed),n)
        opponent=int(scripted.Baseline[args.opponent.upper()])
        winners=[]
        for k in range(2):
            ids=[opponent,opponent];ids[hitter]=scripted.N_BASELINES+k
            r=batch_points(keys,states,pairs,jnp.tile(jnp.array(ids,jnp.int32),(n,1)),bank,world)
            winners.append(np.asarray(r.state.winner))
        payload["point_counterfactual"]={"original_win":float((winners[0]==hitter).sum()/max(1,(winners[0]>=0).sum())),
            "edited_win":float((winners[1]==hitter).sum()/max(1,(winners[1]>=0).sum())),
            "paired":paired_action_difference(winners[1],winners[0],hitter),
            "unresolved":[int((w<0).sum()) for w in winners],"opponent":args.opponent,"replicates":n,
            "warning":"Model-conditioned synthetic evaluation; editing a coefficient affects all decisions where the feature is active."}
    output=json.dumps(payload,indent=2)+"\n"
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(output)
    print(output)


if __name__=="__main__":
    main()
