"""Batched point completion and diagnostics for scripted opponents."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from tennisrl.env.state import sample_state,Reason,World
from tennisrl.env.rally import step
from tennisrl.policies import scripted,grid


class PointResult(NamedTuple):
    state: object
    shot_attempts: object
    launches: object
    contacts: object
    ground_landings: object
    total_physics_steps: object
    total_difficulty: object
    total_failure_prob: object
    speed_limited: object
    initial_fatigue: object
    total_launch_speed: object


def initialize_result(state):
    return PointResult(state,jnp.int32(0),jnp.int32(0),jnp.int32(0),
                       jnp.int32(0),jnp.int32(0),jnp.float32(0),jnp.float32(0),
                       jnp.int32(0),state.fatigue,jnp.float32(0))


def accumulate(result,next_state,info):
    active=~result.state.done
    return PointResult(next_state,result.shot_attempts+active.astype(jnp.int32),
                       result.launches+info.launched.astype(jnp.int32),
                       result.contacts+info.contact.astype(jnp.int32),
                       result.ground_landings+info.landed.astype(jnp.int32),
                       result.total_physics_steps+info.physics_steps,
                       result.total_difficulty+jnp.where(active,info.difficulty,0.),
                       result.total_failure_prob+jnp.where(active,info.failure_prob,0.),
                       result.speed_limited+(info.speed_limited&active).astype(jnp.int32),
                       result.initial_fatigue,
                       result.total_launch_speed+jnp.where(info.launched,jnp.linalg.norm(info.launch[3:6]),0.))


def baseline_point(key,state,profiles,kinds,world=World()):
    initial=(key,initialize_result(state))
    def cond(carry):
        _,result=carry
        return ~result.state.done
    def body(carry):
        key,result=carry
        key,k1,k2=jax.random.split(key,3)
        state=result.state
        choice=scripted.choose(k1,kinds[state.hitter],state,profiles)
        action=grid.decode(choice,state,profiles)
        nxt,info=step(k2,state,action,profiles,world)
        return key,accumulate(result,nxt,info)
    _,result=jax.lax.while_loop(cond,body,initial)
    return result


@jax.jit
def baseline_batch(keys,states,profiles,kinds,world=World()):
    """kinds: (batch,2) scripted policy identifiers. All points independent."""
    return jax.vmap(lambda k,s,p,b:baseline_point(k,s,p,b,world))(keys,states,profiles,kinds)


@jax.jit
def sample_batch(keys,profiles,world=World(),fatigue_min=0.,fatigue_max=.8,coverage=0):
    return jax.vmap(lambda k,p:sample_state(k,p,world,fatigue_min,fatigue_max,coverage))(keys,profiles)
