"""Preregistered matched-state tests. All variants share RNG and profiles.
Run on frozen v5 and a proposed mechanics branch; no policy is trained.
"""
import argparse,json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from tennisrl.env.state import World,Reason,get_profile,observe
from tennisrl.env.action import Action
from tennisrl.env.rally import prepare_attempt,step
from tennisrl.players import racket,strike_zone
from tennisrl.players.fatigue import effective_body,effective_fatigue
from tennisrl.physics import core,Event
from tennisrl.physics.jax_backend import flight
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.evaluation.policies import point
from tennisrl.training.checkpoint import load_policy
from tennisrl.policies import network,grid,scripted
from tools.benchmark_rally import profile_pairs


def controlled(s,p,zratio,prep,hand):
    h=s.hitter;sign=1-2*h;prof=get_profile(p,h);f=s.fatigue[h]
    z=jnp.minimum(prof.body.height*zratio,prof.body.height+prof.body.overhead_clearance-.015)
    pos=jnp.array([[-10.5,0.],[10.5,0.]],jnp.float32)
    offsets,_,_,_=strike_zone.geometry(z,prof.body,f,prof.handedness,h,jnp,prof.fatigue)
    xyz=jnp.concatenate((pos[h]+offsets[hand],jnp.reshape(z,(1,))))
    incoming=jnp.array([-19.*sign,0.,1.2]);omega=jnp.array([0.,-sign*2200*2*jnp.pi/60,0.])
    return s._replace(ball=jnp.concatenate((xyz,incoming,omega)),positions=pos,velocities=jnp.zeros((2,2)),readiness=jnp.zeros(2),pressure=jnp.zeros(2),incoming_bounces=jnp.int32(1),preparation_window=jnp.float32(prep),racket_origins=racket.ready_pose(p.body,jnp))

@jax.jit
def control_batch(states,profiles,z,prep,hand):
    return jax.vmap(controlled,in_axes=(0,0,None,None,None))(states,profiles,z,prep,hand)


def ready_flags(s,ps):
    h=s.hitter;p=get_profile(ps,h);f=s.fatigue[h];imp=effective_fatigue(f,p.fatigue,jnp);body=effective_body(p.body,f,p.fatigue,jnp)
    matched,kinds=strike_zone.matching_options(s.positions[h],s.ball[:3],p.body,f,p.handedness,h,s.incoming_bounces,jnp,p.fatigue)
    local=racket.local_contact(s.positions[h],s.ball[:3],h,jnp)
    times=jax.vmap(lambda k:racket.stroke_ready_time(s.racket_origins[h],local,body,imp,p.strokes,k,jnp,p.handedness))(kinds)
    ready=matched&(times<=s.preparation_window+1e-6)
    return jnp.stack((jnp.any(ready&((kinds==0)|(kinds==1))),jnp.any(ready&(kinds==2)),s.incoming_bounces>0))

@jax.jit
def mechanics(keys,states,profiles,world,kind,pace,spin):
    def single(k,s,p):
        a=Action(jnp.array([10.4,1.7]),pace,jnp.array([0.,spin,0.]),kind,jnp.array([-10.5,0.]))
        _,e,valid,_=prepare_attempt(k,s,a,p,world)
        hit=valid&~e.missed
        f=flight(e.launch,world.ball,world.air,world.court,world.dt)
        legal=hit&(f.event==Event.GROUND)&core.in_bounds(f.state[:3],1-2*s.hitter,world.court,jnp)
        speed=jnp.linalg.norm(e.launch[3:6])*2.23694
        return jnp.array([valid,e.racket_feasible,hit,legal,speed,core.topspin_rpm(e.launch,world.air,jnp),e.racket_speed,e.racket_limit,e.residual,f.event==Event.NET,ready_flags(s,p)[0],ready_flags(s,p)[1],e.failure_prob])
    return jax.vmap(single)(keys,states,profiles)


def summary(x):
    v=np.asarray(x);hit=v[:,2]>0;legal=v[:,3]>0
    def avg(col,mask):return float(v[mask,col].mean()) if mask.any() else None
    return dict(n=len(v),valid=int(v[:,0].sum()),racket_feasible=int(v[:,1].sum()),launched=int(hit.sum()),legal=int(legal.sum()),net=int((hit&(v[:,9]>0)).sum()),mean_legal_mph=avg(4,legal),mean_launch_mph=avg(4,hit),legal_70mph=int((legal&(v[:,4]>=70)).sum()),legal_80mph=int((legal&(v[:,4]>=80)).sum()),mean_legal_topspin=avg(5,legal),mean_racket_speed=avg(6,hit),drive_ready=int(v[:,10].sum()),slice_ready=int(v[:,11].sum()),mean_failure_probability=float(v[:,12].mean()))

@jax.jit
def frozen_rollouts(keys,states,profiles,params,world):
    def single(k,s,p):
        def cond(c):return ~c[1].done
        def body(c):
            k,s,counts=c;k,k1,k2=jax.random.split(k,3)
            ready=ready_flags(s,p);ground=ready[2];both=ready[0]&ready[1]
            logits,_=network.forward(params,observe(s,p,s.hitter,world=world));choice=grid.sample_logits(k1,logits,False,params.action_w)[0];a=grid.decode(choice,s,p)
            n,info=step(k2,s,a,p,world)
            row=jnp.array([ground,ground&ready[0],ground&ready[1],ground&both,ground&both&(a.stroke==2),ground&both&((a.stroke==0)|(a.stroke==1)),ground&(a.stroke==2),ground&((a.stroke==0)|(a.stroke==1))],dtype=jnp.int32)
            counts=counts.at[(s.shot_count>0).astype(jnp.int32)].add(row)
            return k,n,counts
        return jax.lax.while_loop(cond,body,(k,s,jnp.zeros((2,8),jnp.int32)))[2]
    return jax.vmap(single)(keys,states,profiles)

@jax.jit
def paired_points(keys,states,profiles,params,world,kind_mode):
    bank=network.bank_from(params,1);kinds=jnp.full(2,scripted.N_BASELINES,jnp.int32)
    def single(k,s,p):
        k,k1,k2=jax.random.split(k,3)
        logits,_=network.forward(params,observe(s,p,s.hitter,world=world));choice=grid.sample_logits(k1,logits,False,params.action_w)[0]
        a=grid.decode(choice,s,p);prof=get_profile(p,s.hitter);f=1-2*s.hitter
        hand=-prof.handedness*f*(s.ball[1]-s.positions[s.hitter,1]);drive=jnp.where(hand>=0,0,1)
        kind=jnp.where(kind_mode==1,drive,2);a=a._replace(stroke=kind,spin=jnp.where(kind_mode==1,jnp.array([0.,.4,0.]),jnp.array([0.,-.75,0.])))
        nxt,info=step(k2,s,a,p,world);final=point(k,nxt,p,kinds,bank,world).state
        return jnp.array([final.winner==s.hitter,final.winner>=0,info.launched,info.racket_feasible,info.contact,final.reason,ready_flags(s,p)[0]&ready_flags(s,p)[1]],dtype=jnp.float32)
    return jax.vmap(single)(keys,states,profiles)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--n',type=int,default=64);p.add_argument('--seed',type=int,default=36117);p.add_argument('--mechanics-only',action='store_true');a=p.parse_args()
    params,meta=load_policy(a.model);world=World(max_shots=24);n=a.n;key=jax.random.key(a.seed);k1,k2,k3=jax.random.split(key,3);ps=profile_pairs(a.seed+1000,n)
    states=sample_batch(jax.random.split(k1,n),ps,world,.0,.15,1);keys=jax.random.split(k2,n)
    result=dict(seed=a.seed,n=n,checkpoint_points=meta['cumulative_points'],scope='Synthetic matched snapshots; same keys and aim. Native spin +0.4 drive / -0.75 slice, flat sensitivity. Low fatigue.',mechanics=[])
    for height in (.45,.62,.95,1.31):
      for prep in (.25,.45,.65):
       for hand in (0,1):
        ss=control_batch(states,ps,height,prep,hand)
        for pace in (.48,.74,.95):
         for noise in (0.,1.):
          for kind,spin in ((hand,.4),(2,-.75)):
            row=summary(mechanics(keys,ss,ps,world._replace(noise_scale=noise),jnp.int32(kind),jnp.float32(pace),jnp.float32(spin)))
            row.update(height=height,prep=prep,hand=hand,pace=pace,noise=noise,kind=kind,spin=spin);result['mechanics'].append(row)
        if height==.62 and prep==.65:
         for kind in (hand,2):
          row=summary(mechanics(keys,ss,ps,world._replace(noise_scale=0.),jnp.int32(kind),jnp.float32(.95),jnp.float32(0.)));row.update(height=height,prep=prep,hand=hand,pace=.95,noise=0.,kind=kind,spin=0.);result['mechanics'].append(row)
       print('mechanics',height,prep,flush=True)
       a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2)+'\n')
    if not a.mechanics_only:
        r=np.asarray(frozen_rollouts(jax.random.split(k3,n),states,ps,params,world)).sum(axis=0)
        result['readiness']={'columns':['ground','drive_ready','slice_ready','both_ready','both_slice_selected','both_drive_selected','slice_selected','drive_selected'],'initial':r[0].tolist(),'subsequent':r[1].tolist()};print('readiness',result['readiness'],flush=True)
        ss=control_batch(states,ps,.62,.65,0);x=np.asarray(paired_points(keys,ss,ps,params,world,jnp.int32(1)));y=np.asarray(paired_points(keys,ss,ps,params,world,jnp.int32(2)));eligible=(x[:,1]>0)&(y[:,1]>0)&(x[:,6]>0)&(y[:,6]>0);d=x[eligible,0]-y[eligible,0];se=d.std(ddof=1)/np.sqrt(len(d)) if len(d)>1 else 0.
        result['paired']={'n':int(eligible.sum()),'drive_wins':int(x[eligible,0].sum()),'slice_wins':int(y[eligible,0].sum()),'drive_launches':int(x[eligible,2].sum()),'slice_launches':int(y[eligible,2].sum()),'paired_difference':float(d.mean()) if len(d) else None,'normal_95_ci':[float(d.mean()-1.96*se),float(d.mean()+1.96*se)] if len(d) else None};print('paired',result['paired'],flush=True)
        a.out.write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
