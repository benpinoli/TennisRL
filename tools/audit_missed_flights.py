"""Diagnose actual frozen V14 missed-ball trajectories, before changing movement."""
import argparse,json,time
from pathlib import Path
import numpy as np
import jax,jax.numpy as jnp
from tennisrl.env.state import World,observe,stack_profiles,get_profile,Reason
from tennisrl.env.rally import _stage_attempt,simulate_exchange
from tennisrl.players import contact_map as cm,racket,strike_zone
from tennisrl.players.fatigue import effective_fatigue
from tennisrl.players.profiles import sample_population
from tennisrl.policies import grid,network
from tennisrl.training import checkpoint,controller
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.physics import HARD,CLAY,GRASS
from tools.train import sample_pair_batch

FIELDS=('launch','contact','legal_miss','geom','geom_compatible_origin','geom_origin_old_capacity','geom_origin_new_capacity','old_window','new_window','old_contact_opportunity','new_contact_opportunity','old_shell_geom','min_patch_gap_m','min_new_prep_deficit_s','min_old_prep_deficit_s','launch_mph','receiver_id')
@jax.jit
def screen(keys,states,pairs,tactics,ctrl,world,old,new):
    def one(args):
        key,s,p=args;_,kt,kp=jax.random.split(key,3)
        logits,_=network.forward(tactics,observe(s,p,s.hitter,world=world))
        choice=grid.sample_logits(kt,logits,False,tactics.action_w)[0];a=grid.decode(choice,s,p)
        ok,st,k2,_,info=_stage_attempt(kp,s,a,p,world)
        x=controller.features(st,info.launch,p,world);logits,_=controller.forward(ctrl,x)
        intent=jax.random.categorical(jax.random.fold_in(kp,421),logits).astype(jnp.int32)
        r=1-s.hitter;pr=get_profile(p,r);b=pr.body
        def fly(_):
            e,frames=simulate_exchange(info.launch,st,s.hitter,p,a.recovery*(1-2*s.hitter),world,k2,record=True,intent=intent)
            center,face,_,_,_,_,valid,family=cm.profile(old,b,pr.handedness,jnp)
            i,_=cm.profile_index(old,b,jnp)
            def frame(ball,pos,fat,origin,prep,bounces,reason,ready):
                local=racket.local_contact(pos,ball[:3],r,jnp)
                matched,_=cm.match(old,local,b,pr.handedness,bounces,jnp)
                imp=effective_fatigue(fat,pr.fatigue,jnp);cap=1.-.25*imp[1]-.15*imp[2]
                compatible=jnp.linalg.norm(origin-racket.ready_pose(b,jnp))<=cm.READY_TOL
                old_cap=jnp.any(old.prep_loads[i]<=cap,axis=-1);new_cap=jnp.any(new.prep_loads[i]<=cap,axis=-1)
                ot=cm.readiness(old,b,pr.handedness,origin,imp,jnp);nt=cm.readiness(new,b,pr.handedness,origin,imp,jnp)
                geom=jnp.any(matched);old_window=jnp.any(matched&(ot<=prep+1e-6));new_window=jnp.any(matched&(nt<=prep+1e-6))
                legacy,_=strike_zone.matching_options(pos,ball[:3],b,fat,pr.handedness,r,bounces,jnp,pr.fatigue,world.ball.radius)
                delta=local-center;normal=jnp.sum(delta*face,axis=-1);tangent=delta-normal[:,None]*face
                gap=jnp.sqrt(jnp.maximum(abs(normal)-cm.NORMAL_TOL,0.)**2+jnp.maximum(jnp.linalg.norm(tangent,axis=-1)-cm.TANGENT_TOL,0.)**2)
                _,allowed=cm.families(family,bounces,jnp)
                gap=jnp.min(jnp.where(valid&allowed,gap,jnp.inf))
                nd=jnp.min(jnp.where(matched,jnp.maximum(nt-prep,0.),jnp.inf));od=jnp.min(jnp.where(matched,jnp.maximum(ot-prep,0.),jnp.inf))
                return jnp.stack((geom,geom&compatible,jnp.any(matched&old_cap)&compatible,jnp.any(matched&new_cap)&compatible,old_window,new_window,old_window&(ready<=1e-6),new_window&(ready<=1e-6),jnp.any(legacy),gap,nd,od))
            data=jax.vmap(frame)(frames.ball,frames.positions[:,r],frames.fatigue[:,r],frames.racket_origins[:,r],frames.preparation_window,frames.bounces,frames.reason,frames.readiness[:,r])
            live=(jnp.arange(frames.time.shape[0])>0)&(jnp.arange(frames.time.shape[0])<=e.steps)&(frames.reason==int(Reason.ACTIVE))&(frames.ball[:,0]*(2*r-1)>0)
            hits=jnp.any((data[:,:9]>0)&live[:,None],axis=0)
            mins=jnp.min(jnp.where(live[:,None],data[:,9:],jnp.inf),axis=0);mins=jnp.where(jnp.isfinite(mins),mins,-1.)
            legal_miss=(~e.contact)&(e.bounces>0)&((e.reason==int(Reason.DOUBLE_BOUNCE))|(e.reason==int(Reason.NET)))
            return jnp.concatenate((jnp.array([1.,e.contact,legal_miss]),hits.astype(jnp.float32),mins,jnp.array([jnp.linalg.norm(info.launch[3:6])*2.23694,i])))
        return jax.lax.cond(ok,fly,lambda _:jnp.zeros(len(FIELDS),jnp.float32),None)
    return jax.lax.map(one,(keys,states,pairs))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('old','new','tactics','controller','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--batch',type=int,default=64);a=p.parse_args();raw=json.load(open(a.old));o=jax.tree.map(jnp.asarray,cm.load(a.old));n=jax.tree.map(jnp.asarray,cm.load(a.new))
    for f in ('center','face','velocity','omega','valid','family','q','dq'):np.testing.assert_array_equal(getattr(o,f),getattr(n,f))
    t,_=checkpoint.load_policy(a.tactics);c,_=checkpoint.load_policy(a.controller);_,pop=sample_population(1051,44);population=stack_profiles(*[pop[i] for i in raw['profile_ids']]);rows=[]
    for sf,surface,traction in [('hard',HARD,.85),('clay',CLAY,.68),('grass',GRASS,.58)]:
        world=World(max_shots=24,split_step_mode=4,run_through_mode=1,footwork_experiment=6,surface=surface,shoe_traction=traction)
        for prior in (0,1,2):
            seed=98231+100*('hard','clay','grass').index(sf)+10*prior;kp,ks,kk=jax.random.split(jax.random.key(seed),3)
            pairs=sample_pair_batch(kp,population,jnp.zeros(a.batch,jnp.int32));states=sample_batch(jax.random.split(ks,a.batch),pairs,world,coverage=prior)
            start=time.monotonic();x=np.asarray(screen(jax.random.split(kk,a.batch),states,pairs,t,c,world,o,n))
            records=[dict(zip(FIELDS,map(float,r))) for r in x]
            rows.append(dict(surface=sf,prior=prior,seed=seed,records=records))
            miss=x[:,2]>0;print(sf,prior,'launch',int(x[:,0].sum()),'miss',miss.sum(),'geometry',int(x[miss,3].sum()),'old/new time',int(x[miss,7].sum()),int(x[miss,8].sum()),'s',round(time.monotonic()-start,1),flush=True)
            a.out.write_text(json.dumps(dict(complete=False,scope='Actual recorded first flights under frozen V14; only eight exact mapped profiles. Geometry on realized old-controller stance, not counterfactual movement. Valid preterminal receiver-side frames only. -1 indicates no finite margin.',rows=rows),indent=2)+'\n')
    d=json.load(open(a.out));d['complete']=True;a.out.write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
