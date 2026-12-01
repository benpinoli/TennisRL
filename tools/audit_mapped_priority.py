"""E30: diagnostic counterfactual of selecting feasible central stance options."""
import argparse,json,time
from pathlib import Path
import numpy as np
import jax,jax.numpy as jnp
from tennisrl.env.state import World,observe,stack_profiles,get_profile,Reason
from tennisrl.env.rally import _stage_attempt,forecast_intercept,simulate_exchange,prepare_attempt
from tennisrl.players import contact_map as cm,racket,strike_zone
from tennisrl.players.fatigue import effective_fatigue
from tennisrl.players.profiles import sample_population
from tennisrl.policies import grid,network
from tennisrl.training import checkpoint,controller
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.physics import HARD,CLAY,GRASS,flight,Event
from tennisrl.physics.core import in_bounds
from tools.train import sample_pair_batch

@jax.jit
def screen(keys,states,pairs,tactics,ctrl,world,m):
    def one(args):
        key,s,p=args;_,kt,kp,kr,ka=jax.random.split(key,5)
        logits,_=network.forward(tactics,observe(s,p,s.hitter,world=world));choice=grid.sample_logits(kt,logits,False,tactics.action_w)[0];a=grid.decode(choice,s,p)
        ok,st,k2,_,info=_stage_attempt(kp,s,a,p,world);x=controller.features(st,info.launch,p,world);logits,_=controller.forward(ctrl,x)
        intent=jax.random.categorical(jax.random.fold_in(kp,421),logits).astype(jnp.int32);r=1-s.hitter;pr=get_profile(p,r)
        def run(mode):
            w=world._replace(contact_map=m,contact_map_side=r,contact_map_plan_mode=mode)
            f=forecast_intercept(info.launch,st,r,pr,w,intent=intent,diagnose=True)
            e=simulate_exchange(info.launch,st,s.hitter,p,a.recovery*(1-2*s.hitter),w,k2,intent=intent)
            def reply(_):
                next_state=st._replace(ball=e.ball,positions=e.positions,velocities=e.velocities,fatigue=e.fatigue,readiness=e.readiness,hitter=r,incoming_bounces=e.bounces,preparation_window=e.preparation_window,elapsed=st.elapsed+e.time,racket_origins=e.racket_origins)
                old,_=strike_zone.matching_options(e.positions[r],e.ball[:3],pr.body,e.fatigue[r],pr.handedness,r,e.bounces,jnp,pr.fatigue,w.ball.radius)
                local=racket.local_contact(e.positions[r],e.ball[:3],r,jnp);match,_=cm.match(m,local,pr.body,pr.handedness,e.bounces,jnp);times=cm.readiness(m,pr.body,pr.handedness,e.racket_origins[r],effective_fatigue(e.fatigue[r],pr.fatigue,jnp),jnp)
                mapped=(~jnp.any(old))&jnp.any(match&(times<=e.preparation_window+1e-6))
                log,_=network.forward(tactics,observe(next_state,p,r,world=w));ch=grid.sample_logits(kr,log,False,tactics.action_w)[0];act=grid.decode(ch,next_state,p,w)
                _,ex,v,_=prepare_attempt(ka,next_state,act,p,w)
                launched=v&(~ex.missed)
                return jnp.concatenate((jnp.array([mapped,launched,launched&(ex.racket_speed>ex.racket_limit+1e-3)]),ex.launch))
            ret=jax.lax.cond(e.contact,reply,lambda _:jnp.zeros(12,jnp.float32),None)
            i,_=cm.profile_index(m,pr.body,jnp)
            capture=jnp.concatenate((e.ball,e.positions[r],e.velocities[r],e.fatigue[r],e.racket_origins[r],jnp.array([e.preparation_window,e.bounces,i])))
            return jnp.concatenate((jnp.array([f.found&(f.hand>=8),f.mapped_timed_possible,e.contact,(~e.contact)&(e.bounces>0),e.time]),ret,capture))
        return jax.lax.cond(ok,lambda _:jnp.concatenate((jnp.array([1.,r]),run(jnp.int32(0)),run(jnp.int32(1)))),lambda _:jnp.zeros(82,jnp.float32),None)
    return jax.lax.map(one,(keys,states,pairs))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('library','tactics','controller','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--batch',type=int,default=64);p.add_argument('--seed',type=int,default=99101);a=p.parse_args();raw=json.load(open(a.library));m=jax.tree.map(jnp.asarray,cm.load(a.library,joint_timing_difficulty=True));t,_=checkpoint.load_policy(a.tactics);c,_=checkpoint.load_policy(a.controller);_,pop=sample_population(1051,44);population=stack_profiles(*[pop[i] for i in raw['profile_ids']]);rows=[]
    for sf,surface,traction in [('hard',HARD,.85),('clay',CLAY,.68),('grass',GRASS,.58)]:
        world=World(max_shots=24,split_step_mode=4,run_through_mode=1,footwork_experiment=6,surface=surface,shoe_traction=traction)
        for prior in (0,1,2):
            seed=a.seed+100*('hard','clay','grass').index(sf)+10*prior;kp,ks,kk=jax.random.split(jax.random.key(seed),3)
            pairs=sample_pair_batch(kp,population,jnp.zeros(a.batch,jnp.int32));states=sample_batch(jax.random.split(ks,a.batch),pairs,world,coverage=prior)
            x=np.asarray(screen(jax.random.split(kk,a.batch),states,pairs,t,c,world,m));x=x[x[:,0]>0]
            def aggregate(y):
                legal=[]
                for i,r in enumerate(y):
                    if not r[6]:legal.append(False);continue
                    f=flight(r[8:17],world.ball,world.air,world.court);legal.append(bool(f.event==Event.GROUND and in_bounds(f.state[:3],2*(1-int(x[i,1]))-1,world.court,np)))
                legal=np.asarray(legal,bool);return dict(mapped_plans=int(y[:,0].sum()),mapped_timed_possible=int(y[:,1].sum()),contacts=int(y[:,2].sum()),unreturned_after_bounce=int(y[:,3].sum()),mapped_contacts=int(y[:,5].sum()),reply_launches=int(y[:,6].sum()),mapped_reply_launches=int((y[:,5]*y[:,6]).sum()),legal_reply_landings=int(legal.sum()),mapped_legal_reply_landings=int((legal&(y[:,5]>0)).sum()),overlimits=int(y[:,7].sum())),legal
            b=x[:,2:42];q=x[:,42:82];bs,bl=aggregate(b);qs,ql=aggregate(q)
            row=dict(surface=sf,prior=prior,seed=seed,launches=len(x),control=bs,priority=qs,contact_gains=int(((b[:,2]==0)&(q[:,2]>0)).sum()),contact_losses=int(((b[:,2]>0)&(q[:,2]==0)).sum()),legal_reply_gains=int((~bl&ql).sum()),legal_reply_losses=int((bl&~ql).sum()))
            row["mapped_contact_states"]=[dict(receiver=int(x[i,1]),ball=y[17:26].tolist(),position=y[26:28].tolist(),velocity=y[28:30].tolist(),fatigue=y[30:34].tolist(),origin=y[34:37].tolist(),window=float(y[37]),bounces=int(y[38]),profile=int(y[39]),actual_launched=bool(y[6]),actual_legal=bool(ql[i])) for i,y in enumerate(q) if y[5]>0]
            rows.append(row);print({k:v for k,v in row.items() if k!="mapped_contact_states"},flush=True);a.out.write_text(json.dumps(dict(complete=False,scope='Diagnostic preference for feasible mapped stance (not a proposed policy/reward); actual movement and frozen tactical reply, same incoming launch and keys, independent seeds. Reply landing evaluated in free flight; not point win.',rows=rows),indent=2)+'\n')
    d=json.load(open(a.out));d['complete']=True;a.out.write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
