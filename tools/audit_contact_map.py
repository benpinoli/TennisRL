"""Matched frozen V14 audit of mapped-body central contact extension."""
import argparse,json,time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from tennisrl.env.state import World,stack_profiles
from tennisrl.players.profiles import sample_population
from tennisrl.players import contact_map
from tennisrl.physics import HARD,CLAY,GRASS
from tennisrl.training import joint,checkpoint
from tennisrl.policies import network
from tennisrl.evaluation.rollout import sample_batch
from tools.train import sample_pair_batch

def summary(final,tr,sides):
    h,c,f=tr;act=h.actor;rec=c.actor;ret=rec&f.contact
    return dict(points=len(sides),wins=int(np.sum(final.winner==sides)),resolved=int(np.sum(final.winner>=0)),
        decisions=int(rec.sum()),contacts=int(ret.sum()),launches=int((act&f.launched).sum()),attempts=int(act.sum()),
        witness_attempts=int((act&f.witness_attempt).sum()),witness_launches=int((act&f.witness_attempt&f.launched).sum()),
        witness_fail=int((act&f.witness_attempt&~f.launched).sum()),total_launches=int(f.launched.sum()),
        five_plus=int((f.launched.sum(0)>=5).sum()),racket_overlimit=int(f.racket_overlimit.sum()),
        mean_learner_mph=float(f.speed[act&f.launched].mean()*2.23694) if (act&f.launched).any() else None)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--library',type=Path,required=True);p.add_argument('--tactics',type=Path,required=True);p.add_argument('--controller',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--batch',type=int,default=64);p.add_argument('--replicates',type=int,default=1);a=p.parse_args()
    data=json.load(open(a.library));m=jax.tree.map(jnp.asarray,contact_map.load(a.library));t,tm=checkpoint.load_policy(a.tactics);c,cm=checkpoint.load_policy(a.controller)
    _,pop=sample_population(1051,44);population=stack_profiles(*[pop[i] for i in data['profile_ids']]);template=jnp.zeros(a.batch,jnp.int32);tb=network.bank_from(t,1);cb=network.bank_from(c,1)
    rows=[]
    for sf,surface,traction in [('hard',HARD,.85),('clay',CLAY,.68),('grass',GRASS,.58)]:
        world=World(max_shots=24,split_step_mode=4,run_through_mode=1,footwork_experiment=6,surface=surface,shoe_traction=traction)
        for prior in (0,1,2):
            for repeat in range(a.replicates):
                seed=97311+100*('hard','clay','grass').index(sf)+10*prior+repeat;kp,ks,ki,kl=jax.random.split(jax.random.key(seed),4)
                pairs=sample_pair_batch(kp,population,template);states=sample_batch(jax.random.split(ks,a.batch),pairs,world,coverage=prior);sides=jax.random.randint(ki,(a.batch,),0,2);opp=jnp.zeros(a.batch,jnp.int32)
                res=[];wins=[]
                for w in (world,world._replace(contact_map=m,contact_map_side=-2)):
                    start=time.perf_counter();f,tr=jax.device_get(joint.collect(kl,t,c,tb,cb,t,c,states,pairs,sides,opp,w,24,8))
                    row=summary(f,tr,np.asarray(sides));row['seconds']=time.perf_counter()-start;res.append(row);wins.append(np.where(f.winner<0,-1,(f.winner==np.asarray(sides)).astype(int)))
                valid=(wins[0]>=0)&(wins[1]>=0);d=wins[1][valid]-wins[0][valid]
                rows.append(dict(surface=sf,prior=prior,seed=seed,control=res[0],expanded=res[1],gains=int(np.sum(d==1)),losses=int(np.sum(d==-1)),paired=int(valid.sum())))
                out=dict(scope='Frozen final V14 both sides; expanded central witnesses only learner side; exact individually mapped synthetic profiles only, old initial-state prior unchanged; no training.',complete=False,rows=rows)
                a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(out,indent=2)+'\n')
                print(sf,prior,'wins',res[0]['wins'],res[1]['wins'],'contacts',res[0]['contacts'],res[1]['contacts'],'witness attempts/launches',res[1]['witness_attempts'],res[1]['witness_launches'],flush=True)
    out['complete']=True;a.out.write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
