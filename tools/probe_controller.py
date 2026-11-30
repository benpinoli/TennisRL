"""Matched first-flight intent sweep; actual transitions, not intended labels."""
import argparse,json
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from tennisrl.training import controller as c,checkpoint
from tennisrl.env.state import World,observe,get_profile,stack_profiles,Reason
from tennisrl.env.rally import _stage_attempt,_stage_flight,forecast_intercept
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.policies import network,grid
from tennisrl.players import strike_zone
from tennisrl.players.profiles import sample_population
from tools.train import sample_pair_batch

@jax.jit
def initial(keys,states,pairs,tactics,world):
    def one(key,s,p):
        kt,kp,kn=jax.random.split(key,3)
        logits,_=network.forward(tactics,observe(s,p,s.hitter,world=world))
        choice=grid.sample_logits(kt,logits,False,tactics.action_w)[0]
        a=grid.decode(choice,s,p)
        ok,prepared,k2,fb,info=_stage_attempt(kp,s,a,p,world)
        return a,ok,prepared,k2,fb,info,kn
    return jax.vmap(one)(keys,states,pairs)

@jax.jit
def probe(states,pairs,tactics,world,actions,ok,prepared,k2,fb,info,kn,intent):
    def one(s,p,a,valid,st,k,f,i,nk):
        r=1-s.hitter
        rp=get_profile(p,r)
        def act(_):
            forecast=forecast_intercept(i.launch,st,r,rp,world,intent=intent)
            nxt,inf=_stage_flight(k,st,a,p,world,i,intent)
            displacement=(nxt.positions[r]-s.positions[r])*jnp.array([2*r-1,1.])
            speed=jnp.linalg.norm(nxt.velocities[r])
            matched,_=strike_zone.matching_options(nxt.positions[r],nxt.ball[:3],rp.body,nxt.fatigue[r],rp.handedness,r,nxt.incoming_bounces,jnp,rp.fatigue,world.ball.radius)
            fh=jnp.any(matched[::2]);bh=jnp.any(matched[1::2])
            hand=jnp.where(fh&~bh,0,jnp.where(bh&~fh,1,-1))
            def reply(_):
                kt,kp=jax.random.split(nk)
                logits,_=network.forward(tactics,observe(nxt,p,r,world=world))
                choice=grid.sample_logits(kt,logits,False,tactics.action_w)[0]
                a2=grid.decode(choice,nxt,p)
                launch,_,_,_,i2=_stage_attempt(kp,nxt,a2,p,world)
                return launch,jnp.linalg.norm(i2.launch[3:6])
            launched,v=jax.lax.cond(inf.contact,reply,lambda _:(jnp.bool_(False),jnp.float32(0)),None)
            return jnp.stack((forecast.found,forecast.planned_time,forecast.target[0]*(2*r-1),forecast.hand%2,
                inf.contact,inf.duration,displacement[0],speed,hand,nxt.ball[2],nxt.incoming_bounces,nxt.reason,
                launched,v,jnp.linalg.norm(nxt.positions[r]-forecast.target),inf.physics_steps,nxt.velocities[r,0]*(2*r-1),nxt.ball[5])).astype(jnp.float32)
        return jax.lax.cond(valid,act,lambda _:jnp.zeros(18,jnp.float32),None)
    return jax.vmap(one)(states,pairs,actions,ok,prepared,k2,fb,info,kn)

def summarize(x,ok):
    z=x[ok];ret=z[:,4]>0;contact=z[ret]
    avg=lambda x:float(np.mean(x)) if len(x) else None
    return dict(launches=len(z),forecast_found=int(np.sum(z[:,0])),returns=int(ret.sum()),
                return_rate=avg(ret),mean_planned_time=avg(z[:,1]),mean_contact_time=avg(contact[:,5]),
                mean_contact_speed=avg(contact[:,7]),moving_contacts=int(np.sum(contact[:,7]>2.)),
                forward_contacts=int(np.sum(contact[:,6]<-.2)),actual_forehands=int(np.sum(contact[:,8]==0)),
                actual_backhands=int(np.sum(contact[:,8]==1)),unknown_hand=int(np.sum(contact[:,8]<0)),
                volleys=int(np.sum(contact[:,10]==0)),forecast_found_but_missed=int(np.sum((z[:,0]>0)&~ret)),
                mean_contact_height=avg(contact[:,9]),mean_target_error_contact=avg(contact[:,14]),
                forward_velocity_contacts=int(np.sum(contact[:,16]<-.2)),rising_groundstroke_contacts=int(np.sum((contact[:,10]>0)&(contact[:,17]>.2))),
                next_launch=int(z[:,12].sum()),mean_reply_mph=avg(z[z[:,12]>0,13]*2.23694),
                terminal_reason={Reason(i).name:int(np.sum(z[:,11]==i)) for i in range(8)})

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',type=Path,required=True);p.add_argument('--tactics',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',nargs='+',type=int,default=[37410,37411,37412,37413]);p.add_argument('--intents',nargs='+',type=int,default=list(range(19)));p.add_argument('--batch',type=int,default=128);p.add_argument('--timed-run',action='store_true');a=p.parse_args()
    model,meta=checkpoint.load_policy(a.model);tactics,_=checkpoint.load_policy(a.tactics)
    _,profiles=sample_population(1051,44);pop=stack_profiles(*profiles)
    world=World(max_shots=24,split_step_mode=4,run_through_mode=int(a.timed_run));template=jnp.zeros(a.batch,jnp.int32)
    cubes=[];masks=[];feature_rows=[]
    for seed in a.seeds:
        kp,ks,kk=jax.random.split(jax.random.key(seed),3)
        pairs=sample_pair_batch(kp,pop,template);states=sample_batch(jax.random.split(ks,a.batch),pairs,world,coverage=1)
        keys=jax.random.split(kk,a.batch);init=initial(keys,states,pairs,tactics,world)
        x=jax.vmap(lambda s,i,p:c.features(s,i.launch,p,world))(init[2],init[5],pairs)
        logits,_=c.forward(model,x);probs=jax.nn.softmax(logits)
        mask=np.asarray(init[1]);masks.append(mask)
        feature_rows.append(np.asarray(jnp.concatenate((x[:,:38],probs),axis=-1)))
        vals=[]
        for intent in a.intents:
            z=np.asarray(probe(states,pairs,tactics,world,*init,jnp.int32(intent)));vals.append(z)
        cubes.append(np.stack(vals))
        print('seed',seed,'launches',mask.sum(),flush=True)
    cube=np.concatenate(cubes,axis=1);ok=np.concatenate(masks);feat=np.concatenate(feature_rows);rows={}
    for i,intent in enumerate(a.intents):rows[str(intent)]=summarize(cube[i],ok)
    if 0 in a.intents:
        control=cube[a.intents.index(0),:,4]>0
        for i,intent in enumerate(a.intents):
            ret=cube[i,:,4]>0;rows[str(intent)].update(gained=int(np.sum(ok&~control&ret)),lost=int(np.sum(ok&control&~ret)))
    probs=feat[:,38:];mean=probs[ok].mean(0)
    groups={}
    for name,mask in [('near_net',feat[:,9]>-.4),('baseline',feat[:,9]<-.67),('lateral_near',np.abs(feat[:,22])<.2),('lateral_far',np.abs(feat[:,22])>=.4),('high_fatigue',feat[:,17]>.6),('low_fatigue',feat[:,17]<.3),('fast_launch',np.linalg.norm(feat[:,3:6],axis=1)>1.0),('slow_launch',np.linalg.norm(feat[:,3:6],axis=1)<.6)]:
        use=mask&ok
        if use.any():groups[name]=dict(n=int(use.sum()),probabilities=probs[use].mean(0).tolist())
    a.out.parent.mkdir(parents=True,exist_ok=True)
    payload=dict(checkpoint_points=meta['cumulative_points'],timed_run=a.timed_run,intents=c.LABELS,seeds=a.seeds,scope='Paired first flight with identical initial state, frozen tactical launch and flight key; actual contact, not full-point win.',mean_probabilities=mean.tolist(),conditional_probabilities=groups,results=rows)
    a.out.write_text(json.dumps(payload,indent=2)+'\n');np.savez_compressed(a.out.with_suffix('.npz'),cube=cube,ok=ok,features=feat,intents=a.intents)
    for i in a.intents:print(i,c.LABELS[i],rows[str(i)],flush=True)
if __name__=='__main__':main()
