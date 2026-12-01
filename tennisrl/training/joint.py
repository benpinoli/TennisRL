"""Two separate point-reward PPO actors, each acting for its own player."""
from functools import partial
from typing import NamedTuple
import jax
import jax.numpy as jnp
from tennisrl.env.state import observe,get_profile
from tennisrl.env.rally import _stage_attempt,_stage_flight
from tennisrl.policies import network,grid,scripted
from tennisrl.training import controller
from tennisrl.players import strike_zone,contact_map,racket,functional
from tennisrl.players.fatigue import effective_fatigue

# 0 frozen pair, 1 frozen tactics + fixed receiver, 2..5 scripted + fixed,
# 6+ historical joint pair. No advancing opponent from live learner weights.
HISTORY_START=6
class ActorTrace(NamedTuple):
    observations:object
    choices:object
    old_logp:object
    values:object
    actor:object
class FlightTrace(NamedTuple):
    active:object
    launched:object
    contact:object
    speed:object
    stroke:object
    receiver_speed:object
    receiver_depth_delta:object
    racket_overlimit:object
    physics_steps:object
    hitter_side:object
    witness_attempt:object

@partial(jax.jit,static_argnames=('horizon','chunk'))
def collect(key,tactics,ctrl,tbank,cbank,frozen_tactics,frozen_ctrl,states,profiles,sides,opponents,world,horizon=24,chunk=8):
    n=states.done.shape[0];assert n%chunk==0
    td=jax.vmap(lambda s,p:observe(s,p,s.hitter,world=world))(states,profiles).shape[-1]
    cd=jax.vmap(lambda s,p:controller.features(s,s.ball,p,world))(states,profiles).shape[-1]
    hist=opponents>=HISTORY_START
    tp=network.bank_get(tbank,jnp.clip(opponents-HISTORY_START,0,tbank.actor_b.shape[0]-1))
    cp=network.bank_get(cbank,jnp.clip(opponents-HISTORY_START,0,cbank.actor_b.shape[0]-1))
    def body(carry,_):
        s,key=carry;key,kt,ko,ks,kp,kc,kr=jax.random.split(key,7)
        def active(_):
            def local_world(side):
                w=world
                if world.contact_map is not None:w=w._replace(contact_map_side=jnp.where(world.contact_map_side==-2,side,world.contact_map_side))
                if world.functional_mode is not None:w=w._replace(functional_side=jnp.where(world.functional_side==-2,side,world.functional_side))
                return w
            active=~s.done;th=(s.hitter==sides)&active
            obs=jax.vmap(lambda x,p,l:observe(x,p,x.hitter,world=local_world(l)))(s,profiles,sides)
            logits,val=network.forward(tactics,obs);flog,_=network.forward(frozen_tactics,obs);hlog,_=jax.vmap(network.forward)(tp,obs)
            choice,lp,_=jax.vmap(lambda k,l:grid.sample_logits(k,l,False,tactics.action_w))(jax.random.split(kt,n),logits)
            opp_logits=jnp.where(hist[:,None],hlog,flog)
            opp_w=jnp.where(hist[:,None,None],tp.action_w,frozen_tactics.action_w)
            oc,_,_=jax.vmap(lambda k,l,w:grid.sample_logits(k,l,False,w))(jax.random.split(ko,n),opp_logits,opp_w)
            scripts=jax.vmap(scripted.choose)(jax.random.split(ks,n),jnp.clip(opponents-2,0,3),s,profiles)
            oc=jnp.where(((opponents>=2)&(opponents<HISTORY_START))[:,None],scripts,oc)
            actions=jax.vmap(lambda ch,x,p,l:grid.decode(ch,x,p,local_world(l)))(jnp.where(th[:,None],choice,oc),s,profiles,sides)
            attempt_inputs=(jax.random.split(kp,n),s,actions,profiles,sides)
            if world.contact_map is None:
                ok,st,k2,fb,info=jax.vmap(lambda k,x,a,p,l:_stage_attempt(k,x,a,p,local_world(l)))(*attempt_inputs)
            else:
                # Scalar map preserves branch laziness; no articulated
                # impulse solve for ordinary shell contacts.
                def one(g):
                    k,x,a,p,l=g
                    return _stage_attempt(k,x,a,p,local_world(l))
                ok,st,k2,fb,info=jax.lax.map(one,attempt_inputs)
            def witness(x,p,l):
                if world.functional_mode is not None:
                    h=x.hitter;pr=get_profile(p,h);w=local_world(l)
                    old,_=strike_zone.matching_options(x.positions[h],x.ball[:3],pr.body,x.fatigue[h],pr.handedness,h,x.incoming_bounces,jnp,pr.fatigue,world.ball.radius)
                    new,_=functional.matching(w,h,x.positions[h],x.ball,pr,x.fatigue[h],x.incoming_bounces,jnp)
                    return (~x.done)&functional.expanded(w,h,jnp)&(~jnp.any(old))&jnp.any(new)
                if world.contact_map is None:return jnp.bool_(False)
                h=x.hitter;pr=get_profile(p,h);m=contact_map.for_player(local_world(l),h,jnp)
                old,_=strike_zone.matching_options(x.positions[h],x.ball[:3],pr.body,x.fatigue[h],pr.handedness,h,x.incoming_bounces,jnp,pr.fatigue,world.ball.radius)
                local=racket.local_contact(x.positions[h],x.ball[:3],h,jnp)
                matched,_=contact_map.match(m,local,pr.body,pr.handedness,x.incoming_bounces,jnp)
                times=contact_map.readiness(m,pr.body,pr.handedness,x.racket_origins[h],effective_fatigue(x.fatigue[h],pr.fatigue,jnp),jnp)
                return (~x.done)&(~jnp.any(old))&jnp.any(matched&(times<=x.preparation_window+1e-6))
            witness_attempt=jax.vmap(witness)(s,profiles,sides)
            x=jax.vmap(lambda state,l,p:controller.features(state,l,p,world))(st,info.launch,profiles)
            clog,cv=controller.forward(ctrl,x);fclog,_=controller.forward(frozen_ctrl,x);hclog,_=jax.vmap(controller.forward)(cp,x)
            ci=jax.vmap(jax.random.categorical)(jax.random.split(kc,n),clog).astype(jnp.int32)
            ol=jnp.where(hist[:,None],hclog,fclog)
            oi=jax.vmap(jax.random.categorical)(jax.random.split(kr,n),ol).astype(jnp.int32)
            oi=jnp.where((opponents==0)|hist,oi,0)
            ch=(1-s.hitter==sides)&ok;selected=jnp.where(ch,ci,oi)
            clp=jnp.take_along_axis(jax.nn.log_softmax(clog),ci[:,None],axis=-1)[:,0]
            order=jnp.argsort((~ok).astype(jnp.int32),stable=True)
            pack=lambda z:z[order].reshape((n//chunk,chunk)+z.shape[1:])
            group=jax.tree.map(pack,(ok,st,k2,actions,profiles,fb,info,selected,sides))
            def fly_group(g):
                valid,ss,kk,aa,pp,ff,ii,cc,side=g
                def fly(_):
                    result=jax.vmap(lambda k,s,a,p,i,c,l:_stage_flight(k,s,a,p,local_world(l),i,c))(kk,ss,aa,pp,ii,cc,side)
                    return jax.tree.map(lambda a,b:jnp.where(valid.reshape((chunk,)+(1,)*(a.ndim-1)),a,b),result,(ff,ii))
                return jax.lax.cond(jnp.any(valid),fly,lambda _:(ff,ii),None)
            result=jax.lax.map(fly_group,group);inv=jnp.argsort(order)
            nxt,inf=jax.tree.map(lambda a:a.reshape((n,)+a.shape[2:])[inv],result)
            receiver=1-s.hitter;initial=s.positions[jnp.arange(n),receiver];final=nxt.positions[jnp.arange(n),receiver]
            speed=jnp.linalg.norm(nxt.velocities[jnp.arange(n),receiver],axis=-1)
            return nxt,(ActorTrace(obs,choice,lp,val,th),ActorTrace(x,ci[:,None],clp,cv,ch),
                FlightTrace(active,ok,inf.contact,jnp.where(ok,jnp.linalg.norm(info.launch[...,3:6],axis=-1),0.),actions.stroke,speed,
                   (final[:,0]-initial[:,0])*(2*receiver-1),inf.launched&(inf.racket_speed>inf.racket_limit+1e-3),inf.physics_steps,s.hitter,witness_attempt))
        def empty(_):
            z=jnp.zeros(n,jnp.float32);f=jnp.zeros(n,jnp.bool_);i=jnp.zeros(n,jnp.int32)
            return s,(ActorTrace(jnp.zeros((n,td),jnp.float32),jnp.zeros((n,len(grid.SIZES)),jnp.int32),z,z,f),
                      ActorTrace(jnp.zeros((n,cd),jnp.float32),jnp.zeros((n,1),jnp.int32),z,z,f),
                      FlightTrace(f,f,f,z,i,z,z,f,i,i,f))
        nxt,trace=jax.lax.cond(jnp.any(~s.done),active,empty,None)
        return (nxt,key),trace
    (final,_),trace=jax.lax.scan(body,(states,key),None,length=horizon)
    return final,trace
