"""Paired audit of a frozen controller against default baseline on held-out states."""
import argparse,json
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import binomtest
from tennisrl.env.state import World,stack_profiles
from tennisrl.players.profiles import sample_population
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.training import controller as c,checkpoint
from tools.train import sample_pair_batch

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',type=Path,required=True);p.add_argument('--tactics',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--batch',type=int,default=128);p.add_argument('--seed',type=int,default=12023);p.add_argument('--timed-run',action='store_true');p.add_argument('--unseen-profiles',action='store_true');p.add_argument('--force-intent',type=int);a=p.parse_args()
    params,meta=checkpoint.load_policy(a.model);_,_,bank,_,_=checkpoint.load(a.model);tactics,_=checkpoint.load_policy(a.tactics)
    model_control=params._replace(actor_w=jnp.zeros_like(params.actor_w),actor_b=jnp.full_like(params.actor_b,-100.).at[0].set(100.))
    if a.force_intent is not None:params=params._replace(actor_w=jnp.zeros_like(params.actor_w),actor_b=jnp.full_like(params.actor_b,-100.).at[a.force_intent].set(100.))
    _,profiles=sample_population(88431 if a.unseen_profiles else 1051,44);pop=stack_profiles(*profiles)
    world=World(max_shots=24,split_step_mode=4,run_through_mode=int(a.timed_run));template=jnp.zeros(a.batch,jnp.int32)
    results=[];deltas=[]
    for prior in (0,1,2):
        for seed in range(a.seed,a.seed+4):
            k=jax.random.key(seed);kp,kr,ks,kroll=jax.random.split(k,4)
            pairs=sample_pair_batch(kp,pop,template);states=sample_batch(jax.random.split(kr,a.batch),pairs,world,coverage=prior)
            sides=jax.random.randint(ks,(a.batch,),0,2);opp=jnp.zeros(a.batch,jnp.int32)
            rows=[];wins=[]
            for pol in (model_control,params):
                f,tr=jax.device_get(c.collect(kroll,pol,bank,tactics,states,pairs,sides,opp,world,24,8,True))
                actor=tr.actor;ret=actor&tr.contact;resolved=f.winner>=0;win=f.winner==np.asarray(sides)
                wins.append(np.where(resolved,win.astype(int),-1))
                rows.append(dict(wins=int(win.sum()),resolved=int(resolved.sum()),decisions=int(actor.sum()),returns=int(ret.sum()),moving_contacts=int(np.sum(ret&(tr.receiver_contact_speed>2.))),forward_contacts=int(np.sum(ret&(tr.receiver_depth_delta<-.2))),contact_speed_sum=float(np.sum(tr.receiver_contact_speed*ret)),intent_counts=np.bincount(tr.choices[...,0][actor],minlength=c.N_INTENTS).tolist(),racket_overlimit=int(tr.racket_overlimit.sum()),total_launches=int(tr.launches.sum())))
            valid=(wins[0]>=0)&(wins[1]>=0);delta=wins[1][valid]-wins[0][valid];deltas.extend(delta.tolist());g=int(np.sum(delta==1));l=int(np.sum(delta==-1))
            results.append(dict(prior=prior,seed=seed,control=rows[0],learned=rows[1],paired_n=int(valid.sum()),gained=g,lost=l));print(prior,seed,g,l,flush=True)
    delta=np.asarray(deltas);g=int(np.sum(delta==1));l=int(np.sum(delta==-1));n=len(delta)
    rng=np.random.default_rng(87123)
    bootstrap=np.mean(rng.choice(delta,size=(5000,n),replace=True),axis=1)
    payload=dict(checkpoint_points=meta['cumulative_points'],timed_run=a.timed_run,unseen_profiles=a.unseen_profiles,force_intent=a.force_intent,seed=a.seed,points=3*4*a.batch,paired_n=n,win_delta=float(delta.mean()),paired_bootstrap_95=np.quantile(bootstrap,[.025,.975]).tolist(),gained=g,lost=l,mcnemar_exact_p=float(binomtest(g,g+l,p=.5).pvalue) if g+l else 1.,results=results)
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(payload,indent=2)+'\n')
    print('paired summary', {k:v for k,v in payload.items() if k!='results'},flush=True)
if __name__=='__main__':main()
