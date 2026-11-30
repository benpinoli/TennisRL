"""Reward-only receiver policy over physically bounded interception intents.

The receiver acts after the outgoing strike has been realized, before ball
flight. The existing tactical policy is frozen to isolate receiver learning.
"""
from functools import partial
from typing import NamedTuple
import jax
import jax.numpy as jnp
from tennisrl.env.state import observe,get_profile
from tennisrl.env.rally import _stage_attempt,_stage_flight
from tennisrl.policies import network,grid
from . import ppo

N_INTENTS=19
LABELS=("v10_default",)+tuple(f"{t}_{h}_{m}" for t in ("early_forward","balanced","late_retreat") for h in ("either","forehand","backhand") for m in ("settle","run_through"))

def features(s,launch,profiles,world):
    receiver=1-s.hitter
    sign=1-2*receiver
    p=get_profile(profiles,receiver)
    xyz=jnp.array([sign,sign,1.])
    ball=launch[:3]*xyz/jnp.array([12.,5.,3.])
    vel=launch[3:6]*xyz/30.
    spin=launch[6:9]*xyz/400.
    own=s.positions[receiver]*sign/jnp.array([12.,5.])
    other=s.positions[s.hitter]*sign/jnp.array([12.,5.])
    mv=s.velocities[receiver]*sign/8.
    ov=s.velocities[s.hitter]*sign/8.
    # Straight-line estimate is only a feature, not a future observation.
    cross=jnp.clip((s.positions[receiver,0]-launch[0])/jnp.where(jnp.abs(launch[3])>.1,launch[3],.1),0.,3.)
    lateral=(launch[1]+cross*launch[4]-s.positions[receiver,1])*sign/5.
    x=jnp.concatenate((ball,vel,spin,own,other,mv,ov,s.fatigue[receiver],
        jnp.array([cross/3.,lateral,s.readiness[receiver],s.pressure[receiver],
          p.body.height/2.,p.body.wingspan/2.,p.body.mass/100.,p.body.max_speed/8.,
          p.body.acceleration/8.,p.body.braking/10.,p.body.reaction_time/.3,
          p.handedness,p.forehand_preference,world.surface.restitution,world.shoe_traction,
          world.air.density/1.225,world.ball.drag])))
    x=jnp.clip(x,-3.,3.)
    return jnp.concatenate((x,x*x,x*cross/3.,x*lateral))

def initialize(n):
    z=lambda shape:jnp.zeros(shape,jnp.float32)
    # Same portable Network container as tactical checkpoint, independent head.
    return network.Network(z((0,0)),z((0,)),z((0,0)),z((0,)),
        z((n,N_INTENTS)),z((N_INTENTS,)).at[0].set(1.),z((n,1)),z((1,)),z((0,0)))

def forward(params,x):
    return x@params.actor_w+params.actor_b,jnp.tanh((x@params.value_w+params.value_b)[...,0])

class Trace(NamedTuple):
    observations:object
    choices:object
    old_logp:object
    values:object
    actor:object
    launches:object
    contact:object
    receiver_depth_delta:object
    receiver_contact_speed:object
    racket_overlimit:object
    physics_steps:object

@partial(jax.jit,static_argnames=("horizon","chunk","audit"))
def collect(key,params,bank,tactics,states,profiles,sides,opponents,world,horizon=24,chunk=8,audit=False):
    n=states.done.shape[0]
    dim=jax.vmap(lambda s,p:features(s,s.ball,p,world))(states,profiles).shape[-1]
    opp=network.bank_get(bank,jnp.clip(opponents-1,0,bank.actor_b.shape[0]-1))
    def body(carry,_):
        s,key=carry
        key,kt,kp,kc,ko=jax.random.split(key,5)
        def active(_):
            obs=jax.vmap(lambda x,p:observe(x,p,x.hitter,world=world))(s,profiles)
            logits,_=network.forward(tactics,obs)
            choices,_,_=jax.vmap(lambda k,l:grid.sample_logits(k,l,False,tactics.action_w))(jax.random.split(kt,n),logits)
            actions=jax.vmap(grid.decode)(choices,s,profiles)
            ok,st,k2,fb,info=jax.vmap(lambda k,x,a,p:_stage_attempt(k,x,a,p,world))(jax.random.split(kp,n),s,actions,profiles)
            x=jax.vmap(lambda state,l,p:features(state,l,p,world))(st,info.launch,profiles)
            logits,v=forward(params,x)
            logp=jax.nn.log_softmax(logits)
            intent=jax.vmap(jax.random.categorical)(jax.random.split(kc,n),logits).astype(jnp.int32)
            ologits,_=jax.vmap(forward)(opp,x)
            oint=jax.vmap(jax.random.categorical)(jax.random.split(ko,n),ologits).astype(jnp.int32)
            actor=(1-s.hitter==sides)&ok
            selected=jnp.where(actor,intent,jnp.where(opponents==0,0,oint))
            if audit:selected=jnp.where(actor,intent,0)
            lp=jnp.take_along_axis(logp,intent[:,None],axis=-1)[:,0]
            order=jnp.argsort((~ok).astype(jnp.int32),stable=True)
            pack=lambda a:a[order].reshape((n//chunk,chunk)+a.shape[1:])
            group=jax.tree.map(pack,(ok,st,k2,actions,profiles,fb,info,selected,sides))
            def fly_group(g):
                valid,ss,kk,aa,pp,ff,ii,cc,side=g
                def fly(_):
                    result=jax.vmap(lambda k,s,a,p,i,c,l:_stage_flight(k,s,a,p,world._replace(footwork_side=l),i,c))(kk,ss,aa,pp,ii,cc,side)
                    return jax.tree.map(lambda a,b:jnp.where(valid.reshape((chunk,)+(1,)*(a.ndim-1)),a,b),result,(ff,ii))
                return jax.lax.cond(jnp.any(valid),fly,lambda _:(ff,ii),None)
            result=jax.lax.map(fly_group,group)
            inv=jnp.argsort(order)
            nxt,inf=jax.tree.map(lambda a:a.reshape((n,)+a.shape[2:])[inv],result)
            receiver=1-s.hitter
            initial=s.positions[jnp.arange(n),receiver]
            final=nxt.positions[jnp.arange(n),receiver]
            speed=jnp.linalg.norm(nxt.velocities[jnp.arange(n),receiver],axis=-1)
            return nxt,Trace(x,intent[:,None],lp,v,actor,ok,inf.contact,
                (final[:,0]-initial[:,0])*(2*receiver-1),speed,
                inf.launched&(inf.racket_speed>inf.racket_limit+1e-3),inf.physics_steps)
        def empty(_):
            z=jnp.zeros(n,jnp.float32);f=jnp.zeros(n,jnp.bool_)
            return s,Trace(jnp.zeros((n,dim),jnp.float32),jnp.zeros((n,1),jnp.int32),z,z,f,f,f,z,z,f,jnp.zeros(n,jnp.int32))
        nxt,trace=jax.lax.cond(jnp.any(~s.done),active,empty,None)
        return (nxt,key),trace
    (final,_),trace=jax.lax.scan(body,(states,key),None,length=horizon)
    return final,trace

def loss(params,data,cfg):
    logits,v=forward(params,data.observations)
    logp=jax.nn.log_softmax(logits)
    lp=jnp.take_along_axis(logp,data.choices,axis=-1)[:,0]
    entropy=-jnp.sum(jnp.exp(logp)*logp,axis=-1)
    ratio=jnp.exp(jnp.clip(lp-data.old_logp,-20.,20.))
    avg=lambda x:jnp.sum(x*data.mask)/jnp.maximum(data.mask.sum(),1.)
    pl=-avg(jnp.minimum(ratio*data.advantages,jnp.clip(ratio,1-cfg.clip,1+cfg.clip)*data.advantages))
    vl=avg((v-data.returns)**2)
    ent=avg(entropy)
    return pl+cfg.value_weight*vl-cfg.entropy_weight*ent,dict(policy_loss=pl,value_loss=vl,entropy=ent,approx_kl=avg(ratio-1-jnp.log(jnp.maximum(ratio,1e-9))),decisions=data.mask.sum())

@partial(jax.jit,static_argnames=("epochs",))
def update(params,opt,data,cfg=ppo.PPOConfig(),epochs=4):
    def step(_,carry):
        p,o=carry
        (_,stats),g=jax.value_and_grad(loss,has_aux=True)(p,data,cfg)
        p,o,_=ppo.adam_step(p,g,o,cfg)
        return p,o
    params,opt=jax.lax.cond(data.mask.sum()>0,lambda _:jax.lax.fori_loop(0,epochs,step,(params,opt)),lambda _:(params,opt),None)
    _,stats=loss(params,data,cfg)
    return params,opt,stats
