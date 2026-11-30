"""Determine whether witness options are selected by the actual intercept planner."""
import argparse,json,time
from pathlib import Path
import numpy as np
import jax,jax.numpy as jnp
from tennisrl.env.state import World,observe,stack_profiles,get_profile
from tennisrl.env.rally import _stage_attempt,forecast_intercept,simulate_exchange
from tennisrl.players import contact_map as cm
from tennisrl.players.profiles import sample_population
from tennisrl.policies import grid,network
from tennisrl.training import checkpoint,controller
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.physics import HARD,CLAY,GRASS
from tools.train import sample_pair_batch

@jax.jit
def screen(keys,states,pairs,tactics,ctrl,world,old,new):
    def one(args):
        key,s,p=args;_,kt,kp=jax.random.split(key,3)
        logits,_=network.forward(tactics,observe(s,p,s.hitter,world=world));choice=grid.sample_logits(kt,logits,False,tactics.action_w)[0];a=grid.decode(choice,s,p)
        ok,st,k2,_,info=_stage_attempt(kp,s,a,p,world);x=controller.features(st,info.launch,p,world);logits,_=controller.forward(ctrl,x)
        intent=jax.random.categorical(jax.random.fold_in(kp,421),logits).astype(jnp.int32);r=1-s.hitter;pr=get_profile(p,r)
        def fly(_):
            def plan(w):
                f=forecast_intercept(info.launch,st,r,pr,w,intent=intent,diagnose=True)
                return jnp.array([f.found,f.hand,f.planned_time,f.target[0],f.target[1],f.mapped_stance_possible,f.mapped_ready_possible,f.mapped_timed_possible])
            return jnp.concatenate((jnp.array([1.]),plan(world),plan(world._replace(contact_map=old)),plan(world._replace(contact_map=new))))
        return jax.lax.cond(ok,fly,lambda _:jnp.zeros(25,jnp.float32),None)
    return jax.lax.map(one,(keys,states,pairs))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('old','new','tactics','controller','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--batch',type=int,default=64);a=p.parse_args();raw=json.load(open(a.old));o=jax.tree.map(jnp.asarray,cm.load(a.old));n=jax.tree.map(jnp.asarray,cm.load(a.new));t,_=checkpoint.load_policy(a.tactics);c,_=checkpoint.load_policy(a.controller);_,pop=sample_population(1051,44);population=stack_profiles(*[pop[i] for i in raw['profile_ids']]);rows=[]
    for sf,surface,traction in [('hard',HARD,.85),('clay',CLAY,.68),('grass',GRASS,.58)]:
        world=World(max_shots=24,split_step_mode=4,run_through_mode=1,footwork_experiment=6,surface=surface,shoe_traction=traction)
        for prior in (0,1,2):
            seed=98231+100*('hard','clay','grass').index(sf)+10*prior;kp,ks,kk=jax.random.split(jax.random.key(seed),3)
            pairs=sample_pair_batch(kp,population,jnp.zeros(a.batch,jnp.int32));states=sample_batch(jax.random.split(ks,a.batch),pairs,world,coverage=prior);x=np.asarray(screen(jax.random.split(kk,a.batch),states,pairs,t,c,world,o,n));x=x[x[:,0]>0]
            def aggregation(start):
                y=x[:,start:start+8];return dict(feasible=int((y[:,0]>0).sum()),central_selected=int(((y[:,0]>0)&(y[:,1]>=8)).sum()),central_fallback=int(((y[:,0]==0)&(y[:,1]>=8)).sum()),mapped_stance_possible=int((y[:,5]>0).sum()),mapped_ready_possible=int((y[:,6]>0).sum()),mapped_timed_possible=int((y[:,7]>0).sum()))
            row=dict(surface=sf,prior=prior,seed=seed,launches=len(x),legacy=aggregation(1),v15=aggregation(9),v16=aggregation(17),v15_v16_changed_plan=int((np.max(abs(x[:,9:14]-x[:,17:22]),axis=1)>1e-5).sum()));rows.append(row);print(row,flush=True)
            a.out.write_text(json.dumps(dict(complete=False,scope='Frozen first launches same seeds as missed-flight decomposition; forecast only, all receivers eligible; selected central slots distinguished from infeasible fallback.',rows=rows),indent=2)+'\n')
    d=json.load(open(a.out));d['complete']=True;a.out.write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
