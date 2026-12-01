"""E35/E36: independent matched frozen-policy functional kernel/volume ablation."""
import argparse,json,time
from pathlib import Path
import numpy as np
import jax,jax.numpy as jnp
from tennisrl.env.state import World,stack_profiles
from tennisrl.players.profiles import sample_population
from tennisrl.physics import HARD,CLAY,GRASS
from tennisrl.training import joint,checkpoint
from tennisrl.policies import network
from tennisrl.evaluation.rollout import sample_batch
from tools.train import sample_pair_batch
from tools.audit_contact_map import summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('tactics','controller','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--batch',type=int,default=64);p.add_argument('--seed',type=int,default=104301);p.add_argument('--both',action='store_true');p.add_argument('--expanded-mode',type=int,default=2);p.add_argument('--only-expanded',action='store_true');p.add_argument('--compare-mode',type=int,default=1);a=p.parse_args()
    t,_=checkpoint.load_policy(a.tactics);c,_=checkpoint.load_policy(a.controller);tb=network.bank_from(t,1);cb=network.bank_from(c,1)
    _,pop=sample_population(1051,44);population=stack_profiles(*pop);template=jnp.zeros(a.batch,jnp.int32);rows=[]
    for sf,surface,traction in [('hard',HARD,.85),('clay',CLAY,.68),('grass',GRASS,.58)]:
        base=World(max_shots=24,split_step_mode=4,run_through_mode=1,footwork_experiment=6,surface=surface,shoe_traction=traction)
        for prior in (0,1,2):
            seed=a.seed+100*('hard','clay','grass').index(sf)+10*prior;kp,ks,ki,kl=jax.random.split(jax.random.key(seed),4)
            pairs=sample_pair_batch(kp,population,template);states=sample_batch(jax.random.split(ks,a.batch),pairs,base,coverage=prior);sides=jax.random.randint(ki,(a.batch,),0,2);opp=jnp.zeros(a.batch,jnp.int32)
            scores=[];wins=[]
            for mode in ((None,a.expanded_mode) if a.only_expanded else (None,a.compare_mode,a.expanded_mode)):
                w=base._replace(functional_mode=mode,functional_side=-1 if a.both else -2)
                start=time.monotonic();f,tr=jax.device_get(joint.collect(kl,t,c,tb,cb,t,c,states,pairs,sides,opp,w,24,8));s=summary(f,tr,np.asarray(sides));s['seconds']=time.monotonic()-start
                h,ct,fl=tr;launched=fl.launched;focal=h.actor&launched;v=fl.speed[focal]*2.23694
                s.update(focal_speeds_mph=[float(np.min(v)),float(np.mean(v)),float(np.max(v))] if len(v) else [],focal_80mph=int((v>=80).sum()),focal_85mph=int((v>=85).sum()),stroke_histogram=np.bincount(fl.stroke[focal],minlength=10).tolist(),rally_shots_histogram=np.bincount(launched.sum(0),minlength=25).tolist())
                scores.append(s);wins.append(np.where(f.winner<0,-1,(f.winner==np.asarray(sides)).astype(int)))
            row=dict(surface=sf,prior=prior,seed=seed,control=scores[0],functional_expanded=scores[-1])
            if not a.only_expanded:row["functional_narrow"]=scores[1]
            for name,i in ([('expanded',1)] if a.only_expanded else [('narrow',1),('expanded',2)]):
                v=(wins[0]>=0)&(wins[i]>=0);d=wins[i][v]-wins[0][v];row[name+'_gains']=int((d==1).sum());row[name+'_losses']=int((d==-1).sum());row[name+'_paired']=int(v.sum())
            rows.append(row);print(sf,prior,[(x['wins'],x['contacts'],x['witness_attempts'],x['witness_launches'],round(x['seconds'],2)) for x in scores],flush=True)
            a.out.write_text(json.dumps(dict(complete=False,scope='Independent 44-profile frozen V14 matched points; legacy control, functional kernel only, then continuous geometry; same initial states/random keys/reward. Witness counters are new (outside legacy union) functional attempts, not joint witnesses.',both=a.both,expanded_mode=a.expanded_mode,compare_mode=a.compare_mode,rows=rows),indent=2)+'\n')
    d=json.load(open(a.out));d['complete']=True;a.out.write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
