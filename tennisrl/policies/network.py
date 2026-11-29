"""Small JAX-native actor-critic with independent categorical action heads."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from .grid import N_LOGITS


class Network(NamedTuple):
    w1: object
    b1: object
    w2: object
    b2: object
    actor_w: object
    actor_b: object
    value_w: object
    value_b: object
    action_w: object  # autoregressive named action-to-action logit coefficients


def initialize(key,obs_dim,hidden=96):
    k1,k2,k3,k4=jax.random.split(key,4)
    def weights(k,shape,scale):
        return jax.random.normal(k,shape,dtype=jnp.float32)*scale/jnp.sqrt(shape[0])
    return Network(weights(k1,(obs_dim,hidden),1.25),jnp.zeros(hidden,jnp.float32),
                   weights(k2,(hidden,hidden),1.25),jnp.zeros(hidden,jnp.float32),
                   weights(k3,(hidden,N_LOGITS),.05),jnp.zeros(N_LOGITS,jnp.float32),
                   weights(k4,(hidden,1),.3),jnp.zeros(1,jnp.float32),jnp.zeros((N_LOGITS,N_LOGITS),jnp.float32))


def initialize_multinomial(key,obs_dim):
    """A zero-hidden-layer actor; existing NPZ layout remains compatible."""
    from .context import N_FEATURES
    if obs_dim!=101:
        raise ValueError("Racket-v4 contextual policy requires 101-feature observation schema")
    return Network(jnp.zeros((obs_dim,0),jnp.float32),jnp.zeros(0,jnp.float32),
                   jnp.zeros((0,0),jnp.float32),jnp.zeros(0,jnp.float32),
                   jnp.zeros((N_FEATURES,N_LOGITS),jnp.float32),jnp.zeros(N_LOGITS,jnp.float32),
                   jnp.zeros((N_FEATURES,1),jnp.float32),jnp.zeros(1,jnp.float32),jnp.zeros((N_LOGITS,N_LOGITS),jnp.float32))


def is_multinomial(params):
    return params.w1.shape[-1]==0


def forward(params,obs):
    if is_multinomial(params):
        from .context import features
        x=features(obs)
    else:
        x=jnp.tanh(obs@params.w1+params.b1)
        x=jnp.tanh(x@params.w2+params.b2)
    logits=x@params.actor_w+params.actor_b
    value=jnp.tanh((x@params.value_w+params.value_b)[...,0])
    return logits,value


def bank_from(params,size):
    return jax.tree.map(lambda x:jnp.repeat(x[None],size,axis=0),params)


def bank_set(bank,index,params):
    return jax.tree.map(lambda xs,x:xs.at[index].set(x),bank,params)


def bank_get(bank,index):
    return jax.tree.map(lambda x:x[index],bank)
