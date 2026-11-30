"""Matched ordinary V15 versus V16-only timing ablation, frozen V14 weights."""
import argparse,json,time
from pathlib import Path
import numpy as np
import jax,jax.numpy as jnp
from tennisrl.env.state import World,stack_profiles
from tennisrl.players import contact_map
from tennisrl.players.profiles import sample_population
from tennisrl.physics import HARD,CLAY,GRASS
from tennisrl.training import joint,checkpoint
from tennisrl.policies import network
from tennisrl.evaluation.rollout import sample_batch
from tools.train import sample_pair_batch
from tools.audit_contact_map import summary

@jax.jit
def evaluate(key,t,c,tb,cb,states,pairs,sides,opp,w):
    return joint.collect(key,t,c,tb,cb,t,c,states,pairs,sides,opp,w,24,8)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('old','new','tactics','controller','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--batch',type=int,default=128);p.add_argument('--derived-difficulty',action='store_true');a=p.parse_args();d=json.load(open(a.old));o=jax.tree.map(jnp.asarray,contact_map.load(a.old,joint_timing_difficulty=False));n=jax.tree.map(jnp.asarray,contact_map.load(a.new,joint_timing_difficulty=a.derived_difficulty))
    for f in o._fields:
        if f not in ('prep_windows','prep_loads','joint_timing_difficulty'):np.testing.assert_array_equal(np.asarray(getattr(o,f)),np.asarray(getattr(n,f)))
    t,_=checkpoint.load_policy(a.tactics);c,_=checkpoint.load_policy(a.controller);tb=network.bank_from(t,1);cb=network.bank_from(c,1)
    _,pop=sample_population(1051,44);population=stack_profiles(*[pop[i] for i in d['profile_ids']]);template=jnp.zeros(a.batch,jnp.int32);rows=[]
    for sf,surface,traction in [('hard',HARD,.85),('clay',CLAY,.68),('grass',GRASS,.58)]:
        world=World(max_shots=24,split_step_mode=4,run_through_mode=1,footwork_experiment=6,surface=surface,shoe_traction=traction,contact_map_side=-2)
        for prior in (0,1,2):
            seed=98671+100*('hard','clay','grass').index(sf)+10*prior;kp,ks,ki,kl=jax.random.split(jax.random.key(seed),4)
            pairs=sample_pair_batch(kp,population,template);states=sample_batch(jax.random.split(ks,a.batch),pairs,world,coverage=prior);sides=jax.random.randint(ki,(a.batch,),0,2);opp=jnp.zeros(a.batch,jnp.int32)
            res=[];wins=[]
            for m in (o,n):
                start=time.monotonic();f,tr=jax.device_get(evaluate(kl,t,c,tb,cb,states,pairs,sides,opp,world._replace(contact_map=m)))
                row=summary(f,tr,np.asarray(sides));row['seconds']=time.monotonic()-start;res.append(row);wins.append(np.where(f.winner<0,-1,(f.winner==np.asarray(sides)).astype(int)))
            valid=(wins[0]>=0)&(wins[1]>=0);diff=wins[1][valid]-wins[0][valid]
            rows.append(dict(surface=sf,prior=prior,seed=seed,control=res[0],variable=res[1],gains=int((diff==1).sum()),losses=int((diff==-1).sum()),paired=int(valid.sum())))
            print(sf,prior,'wins',res[0]['wins'],res[1]['wins'],'contacts',res[0]['contacts'],res[1]['contacts'],'witness',res[0]['witness_attempts'],res[1]['witness_attempts'],'launches',res[0]['witness_launches'],res[1]['witness_launches'],flush=True)
            a.out.write_text(json.dumps(dict(complete=False,scope='V15 original 0.58s vs same exact contact templates with certified faster timing alternatives on focal side only; same frozen V14 policies, independent seeds, ordinary priors, same reward, no training. See derived_difficulty flag.',derived_difficulty=a.derived_difficulty,rows=rows),indent=2)+'\n')
    d=json.load(open(a.out));d['complete']=True;a.out.write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
