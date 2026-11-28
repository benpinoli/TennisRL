"""Paired Monte Carlo evaluation of forced first actions from one state."""
import jax
import jax.numpy as jnp
from typing import NamedTuple
from tennisrl.env.rally import step
from tennisrl.env.state import World
from .policies import point


class Counterfactual(NamedTuple):
    winner: object
    reason: object
    first_reason: object
    first_contact: object
    first_landed: object
    first_landing: object
    first_launched: object
    first_launch_speed: object
    first_spin_rpm: object
    shot_attempts: object
    total_elapsed: object


def forced_point(key,snapshot,action,profiles,kinds,bank,world,greedy):
    ka,kb=jax.random.split(key)
    nxt,info=step(ka,snapshot,action,profiles,world)
    result=point(kb,nxt,profiles,kinds,bank,world,greedy)
    return Counterfactual(result.state.winner,result.state.reason,nxt.reason,info.contact,
                          info.landed,info.first_landing,info.launched,
                          jnp.where(info.launched,jnp.linalg.norm(info.launch[3:6]),0.),
                          info.launch[6:9]*60/(2*jnp.pi),result.shot_attempts+1,result.state.elapsed)


@jax.jit
def evaluate_action(keys,snapshot,action,profiles,kinds,bank,world=World(),greedy=False):
    """All keys share exactly the same state and intervention."""
    return jax.vmap(lambda k:forced_point(k,snapshot,action,profiles,kinds,bank,world,greedy))(keys)


@jax.jit
def evaluate_actions(keys,snapshot,actions,profiles,kinds,bank,world=World(),greedy=False):
    """Leading action axis; each action uses the SAME replicate keys."""
    return jax.vmap(lambda a:evaluate_action(keys,snapshot,a,profiles,kinds,bank,world,greedy))(actions)
