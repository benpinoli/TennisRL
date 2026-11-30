"""Monte Carlo PPO for finite zero-sum points.

No tactical or intermediate reward. A learner decision receives +1/-1 from
the terminal winner; unresolved trajectories are masked rather than
inventing a winner. Opponent actions are not used as learner samples.
"""
from functools import partial
from typing import NamedTuple
import jax
import jax.numpy as jnp
from tennisrl.env.state import observe,World
from tennisrl.physics import core
from tennisrl.env.rally import batch_step,batch_step_grouped,batch_step_staged
from tennisrl.policies import grid,scripted,network


class Trace(NamedTuple):
    observations: object
    choices: object
    old_logp: object
    values: object
    active: object
    actor: object
    launched: object
    contact: object
    physics_steps: object
    launch_speed: object
    racket_speed: object
    racket_limit: object
    racket_limited: object
    racket_feasible: object
    launch_topspin: object
    stroke: object


class Dataset(NamedTuple):
    observations: object
    choices: object
    old_logp: object
    returns: object
    advantages: object
    mask: object


class Adam(NamedTuple):
    first: object
    second: object
    count: object


class PPOConfig(NamedTuple):
    learning_rate: float=.0008
    clip: float=.2
    value_weight: float=.5
    entropy_weight: float=.012
    grad_clip: float=.8


def adam_init(params):
    zeros=jax.tree.map(jnp.zeros_like,params)
    return Adam(zeros,zeros,jnp.int32(0))


def adam_step(params,gradient,optimizer,config):
    grad_norm=jnp.sqrt(sum(jnp.sum(x*x) for x in jax.tree.leaves(gradient)))
    gradient=jax.tree.map(lambda x:x*jnp.minimum(1.,config.grad_clip/jnp.maximum(grad_norm,1e-8)),gradient)
    first=jax.tree.map(lambda a,g:.9*a+.1*g,optimizer.first,gradient)
    second=jax.tree.map(lambda a,g:.999*a+.001*g*g,optimizer.second,gradient)
    count=optimizer.count+1
    params=jax.tree.map(lambda p,m,v:p-config.learning_rate*(m/(1-.9**count))/
                        (jnp.sqrt(v/(1-.999**count))+1e-8),params,first,second)
    return params,Adam(first,second,count),grad_norm


@partial(jax.jit,static_argnames=("horizon","simulation_chunk","simulation_staged"))
def collect(key,params,bank,states,profiles,learner_sides,opponents,world=World(),horizon=24,simulation_chunk=0,simulation_staged=False):
    """Collect independent points against scripted or historical opponents.

    Opponent IDs < N_BASELINES are scripted. Higher IDs index frozen
    policy snapshots. Exactly one learner side is used per point.
    """
    batch=states.ball.shape[0]
    obs_dim=jax.vmap(lambda s,p:observe(s,p,s.hitter,world=world))(states,profiles).shape[-1]
    opp_params=network.bank_get(bank,jnp.clip(opponents-scripted.N_BASELINES,0,bank.b1.shape[0]-1))

    def loop(carry,_):
        states,key=carry
        key,ks,kstep=jax.random.split(key,3)

        def active_play(_):
            active=~states.done
            actor=(states.hitter==learner_sides)&active
            obs=jax.vmap(lambda s,p:observe(s,p,s.hitter,world=world))(states,profiles)
            logits,values=network.forward(params,obs)
            opp_logits,_=jax.vmap(network.forward)(opp_params,obs)
            keys=jax.random.split(ks,batch*3).reshape(3,batch)
            learner_choice,lp,_=jax.vmap(lambda k,l:grid.sample_logits(k,l,False,params.action_w))(keys[0],logits)
            learned_choice,_,_=jax.vmap(lambda k,l,w:grid.sample_logits(k,l,False,w))(keys[1],opp_logits,opp_params.action_w)
            script_choice=jax.vmap(scripted.choose)(keys[2],opponents,states,profiles)
            opp_choice=jnp.where((opponents<scripted.N_BASELINES)[:,None],script_choice,learned_choice)
            choice=jnp.where(actor[:,None],learner_choice,opp_choice)
            actions=jax.vmap(grid.decode)(choice,states,profiles)
            physics_keys=jax.random.split(kstep,batch)
            if simulation_staged:
                nxt,info=batch_step_staged(physics_keys,states,actions,profiles,world,simulation_chunk)
            elif simulation_chunk:
                nxt,info=batch_step_grouped(physics_keys,states,actions,profiles,world,simulation_chunk)
            else:
                nxt,info=batch_step(physics_keys,states,actions,profiles,world)
            trace=Trace(obs,choice,lp,values,active,actor,info.launched,info.contact,
                        info.physics_steps,jnp.where(info.launched,jnp.linalg.norm(info.launch[:,3:6],axis=-1),0.),
                        info.racket_speed,info.racket_limit,info.racket_limited,info.racket_feasible,
                        jnp.where(info.launched,jax.vmap(lambda s:core.topspin_rpm(s,world.air,jnp))(info.launch),0.),actions.stroke)
            return nxt,trace
        def finished(_):
            z=jnp.zeros(batch,jnp.float32)
            false=jnp.zeros(batch,jnp.bool_)
            return states,Trace(jnp.zeros((batch,obs_dim),jnp.float32),
                                jnp.zeros((batch,len(grid.SIZES)),jnp.int32),
                                z,z,false,false,false,false,jnp.zeros(batch,jnp.int32),z,z,z,false,false,z,jnp.zeros(batch,jnp.int32))
        nxt,trace=jax.lax.cond(jnp.any(~states.done),active_play,finished,operand=None)
        return (nxt,key),trace
    (final,_),trace=jax.lax.scan(loop,(states,key),None,length=horizon)
    return final,trace


def dataset_from(final,trace,learner_sides):
    valid=trace.actor&(final.winner[None,:]>=0)
    reward=jnp.where(final.winner==learner_sides,1.,-1.)
    reward=jnp.where(final.winner>=0,reward,0.)
    returns=jnp.broadcast_to(reward,trace.values.shape)
    advantages=returns-trace.values
    mask=valid.astype(jnp.float32)
    count=jnp.maximum(mask.sum(),1.)
    mean=(advantages*mask).sum()/count
    std=jnp.sqrt(((advantages-mean)**2*mask).sum()/count+1e-6)
    advantages=(advantages-mean)/jnp.maximum(std,.1)
    return Dataset(trace.observations.reshape((-1,trace.observations.shape[-1])),
                   trace.choices.reshape((-1,trace.choices.shape[-1])),
                   trace.old_logp.reshape(-1),returns.reshape(-1),advantages.reshape(-1),
                   mask.reshape(-1))


def loss(params,data,config):
    logits,value=network.forward(params,data.observations)
    lp,entropy=grid.log_prob(logits,data.choices,params.action_w)
    ratio=jnp.exp(jnp.clip(lp-data.old_logp,-20.,20.))
    count=jnp.maximum(data.mask.sum(),1.)
    avg=lambda x:(x*data.mask).sum()/count
    unclipped=ratio*data.advantages
    clipped=jnp.clip(ratio,1-config.clip,1+config.clip)*data.advantages
    policy=-avg(jnp.minimum(unclipped,clipped))
    vloss=avg((value-data.returns)**2)
    ent=avg(entropy)/len(grid.SIZES)
    total=policy+config.value_weight*vloss-config.entropy_weight*ent
    stats={"loss":total,"policy_loss":policy,"value_loss":vloss,"entropy_per_head":ent,
           "approx_kl":avg((ratio-1)-jnp.log(jnp.maximum(ratio,1e-9))),
           "clip_fraction":avg((jnp.abs(ratio-1)>config.clip).astype(jnp.float32)),
           "learner_decisions":data.mask.sum(),
           "value_accuracy":avg((jnp.sign(value)==data.returns).astype(jnp.float32))}
    return total,stats


@partial(jax.jit,static_argnames=("epochs",))
def update(params,optimizer,data,config=PPOConfig(),epochs=4):
    # Full masked batch; no fabricated samples for padded or unresolved points.
    def body(_,carry):
        params,opt,_=carry
        (_,stats),grad=jax.value_and_grad(loss,has_aux=True)(params,data,config)
        params,opt,norm=adam_step(params,grad,opt,config)
        return params,opt,norm
    def train(_):
        return jax.lax.fori_loop(0,epochs,body,(params,optimizer,jnp.float32(0)))
    params,optimizer,norm=jax.lax.cond(data.mask.sum()>0,train,
                                      lambda _:(params,optimizer,jnp.float32(0)),operand=None)
    _,stats=loss(params,data,config)
    stats["gradient_norm"]=norm
    return params,optimizer,stats


@partial(jax.jit,static_argnames=("capacity",))
def compact(data,key,capacity):
    """Fixed-shape uniform subset of valid decisions, avoiding padded MLP work.

    All valid decisions are retained when capacity permits. When overloaded,
    independent random priorities choose a uniform subset, not a biased early
    rally slice. Masked fillers remain zero-weight.
    """
    score=jnp.where(data.mask>0,jax.random.uniform(key,data.mask.shape),-1.)
    _,indices=jax.lax.top_k(score,capacity)
    return jax.tree.map(lambda x:x[indices],data)
