"""Matched frozen-V12, one-intervention-at-a-time receiver and recovery audit."""
import argparse,json
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import binomtest
from tennisrl.env.state import World,stack_profiles
from tennisrl.physics import HARD,CLAY,GRASS
from tennisrl.players.profiles import sample_population
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.training import controller as c,checkpoint
from tools.train import sample_pair_batch

LABELS=('native_v12','split_impulse','braking_plant','early_settle','full_post_hit_plant','unused','combined','impulse_early_settle')
SURFACES=(('hard',HARD,.85),('clay',CLAY,.68),('grass',GRASS,.58))

def summarize(f,tr,sides):
    actor=tr.actor;ret=actor&tr.contact;win=f.winner==np.asarray(sides);resolved=f.winner>=0
    reply=ret[:-1]&tr.launches[1:]
    return dict(wins=int(win.sum()),resolved=int(resolved.sum()),decisions=int(actor.sum()),returns=int(ret.sum()),
                moving_contacts=int(np.sum(ret&(tr.receiver_contact_speed>2.))),settled_contacts=int(np.sum(ret&(tr.receiver_contact_speed<.75))),
                forward_contacts=int(np.sum(ret&(tr.receiver_depth_delta<-.2))),contact_speed_sum=float(np.sum(tr.receiver_contact_speed*ret)),
                next_reply_launches=int(reply.sum()),racket_overlimit=int(tr.racket_overlimit.sum()),total_launches=int(tr.launches.sum()))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',type=Path,required=True);p.add_argument('--tactics',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=84351);p.add_argument('--batch',type=int,default=128);p.add_argument('--replicates',type=int,default=2);p.add_argument('--modes',nargs='+',type=int,default=[0,1,2,3]);a=p.parse_args()
    assert a.modes[0]==0 and len(set(a.modes))==len(a.modes)
    params,meta=checkpoint.load_policy(a.model);_,_,bank,_,_=checkpoint.load(a.model);tactics,_=checkpoint.load_policy(a.tactics)
    _,profiles=sample_population(1051,44);pop=stack_profiles(*profiles);template=jnp.zeros(a.batch,jnp.int32)
    rows=[];deltas={i:[] for i in a.modes[1:]}
    for j,(surface,surface_model,traction) in enumerate(SURFACES):
        world=World(max_shots=24,split_step_mode=4,run_through_mode=1,surface=surface_model,shoe_traction=traction)
        for prior in (0,1,2):
            for rep in range(a.replicates):
                seed=a.seed+100*j+10*prior+rep;k=jax.random.key(seed);kp,kr,ks,kroll=jax.random.split(k,4)
                pairs=sample_pair_batch(kp,pop,template);states=sample_batch(jax.random.split(kr,a.batch),pairs,world,coverage=prior)
                sides=jax.random.randint(ks,(a.batch,),0,2);opp=jnp.zeros(a.batch,jnp.int32)
                results=[];wins=[]
                for mode in a.modes:
                    f,tr=jax.device_get(c.collect(kroll,params,bank,tactics,states,pairs,sides,opp,world._replace(footwork_experiment=mode),24,8,True))
                    results.append(summarize(f,tr,sides));wins.append(np.where(f.winner<0,-1,(f.winner==np.asarray(sides)).astype(int)))
                gains=[];losses=[];n=[]
                for ix,mode in enumerate(a.modes[1:],1):
                    valid=(wins[0]>=0)&(wins[ix]>=0);delta=wins[ix][valid]-wins[0][valid];deltas[mode].extend(delta.tolist());gains.append(int(np.sum(delta==1)));losses.append(int(np.sum(delta==-1)));n.append(int(valid.sum()))
                row=dict(surface=surface,prior=prior,seed=seed,results=results,gains=gains,losses=losses,paired_n=n);rows.append(row);print(surface,prior,seed,'wins',[x['wins'] for x in results],'contacts',[x['returns'] for x in results],flush=True)
    summaries={}
    for mode in a.modes[1:]:
        delta=np.asarray(deltas[mode]);n=len(delta);g=int(np.sum(delta==1));l=int(np.sum(delta==-1));rng=np.random.default_rng(87123)
        # Matched outcome bootstrap, not independent policy standard errors.
        boot=np.array([rng.choice(delta,size=n,replace=True).mean() for _ in range(5000)])
        summaries[LABELS[mode]]=dict(paired_n=n,gained=g,lost=l,win_delta=float(delta.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),mcnemar_p=float(binomtest(g,g+l,.5).pvalue) if g+l else 1.)
    result=dict(checkpoint_points=meta['cumulative_points'],points_per_mode=len(rows)*a.batch,labels=[LABELS[i] for i in a.modes],modes=a.modes,scope='Single selected player uses experimental mechanics; opponent uses fixed V10 receiver and frozen V10 tactics; same V12 receiver policy, RNG and states; 3 surfaces × 3 priors. No training.',summary=summaries,rows=rows)
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(summaries),flush=True)
if __name__=='__main__':main()
