"""A factorized action grid; tactical spatial/pace/recovery choices remain free."""
import jax
import jax.numpy as jnp
from tennisrl.env.action import Action, preferred_stroke
from tennisrl.env.state import get_profile
from tennisrl.players.profiles import Stroke

# Inclusive choice counts for independent categorical heads.
DEPTH=jnp.array([3.2,5.8,8.2,10.4],jnp.float32)
LATERAL=jnp.array([-3.35,-1.7,0.,1.7,3.35],jnp.float32)
PACE=jnp.array([.22,.48,.74,.95],jnp.float32)
SPIN=jnp.array([[0.,0.,0.],[0.,.40,0.],[0.,.82,0.],
                [0.,-.75,0.],[0.,.25,-.65],[0.,.25,.65]],jnp.float32)
# -1 = choose mechanically appropriate stroke. Other options are specific.
STROKES=jnp.array([-1,int(Stroke.SLICE),int(Stroke.DROP),int(Stroke.LOB),
                   int(Stroke.DEFENSIVE_FLICK)],jnp.int32)
RECOVERY_DEPTH=jnp.array([-4.8,-8.,-10.5,-12.2],jnp.float32)
RECOVERY_LATERAL=jnp.array([-2.7,0.,2.7],jnp.float32)
SIZES=(4,5,4,6,5,4,3)
OFFSETS=tuple(sum(SIZES[:i]) for i in range(len(SIZES)+1))
N_LOGITS=sum(SIZES)


def decode(choice,state,profiles):
    p=get_profile(profiles,state.hitter)
    stroke=STROKES[choice[4]]
    stroke=jnp.where(stroke<0,preferred_stroke(state.hitter,p,state.ball,
                                              state.positions[state.hitter],
                                              state.incoming_bounces),stroke).astype(jnp.int32)
    return Action(jnp.stack((DEPTH[choice[0]],LATERAL[choice[1]])),PACE[choice[2]],
                  SPIN[choice[3]],stroke,
                  jnp.stack((RECOVERY_DEPTH[choice[5]],RECOVERY_LATERAL[choice[6]])))


def random_choice(key):
    keys=jax.random.split(key,len(SIZES))
    return jnp.stack([jax.random.randint(k,(),0,n,dtype=jnp.int32) for k,n in zip(keys,SIZES)])


def sample_logits(key,logits,greedy=False):
    """Sample all factorized heads. Return joint log-prob and summed entropy."""
    keys=jax.random.split(key,len(SIZES))
    choices=[];logs=[];entropies=[]
    for i,k in enumerate(keys):
        head=logits[OFFSETS[i]:OFFSETS[i+1]]
        logp=jax.nn.log_softmax(head)
        index=jnp.where(greedy,jnp.argmax(head),jax.random.categorical(k,head)).astype(jnp.int32)
        choices.append(index);logs.append(logp[index]);entropies.append(-jnp.sum(jnp.exp(logp)*logp))
    return jnp.stack(choices),jnp.sum(jnp.stack(logs)),jnp.sum(jnp.stack(entropies))


def log_prob(logits,choices):
    """Differentiable joint log-probability and entropy of selected heads."""
    lp=0.;ent=0.
    for i in range(len(SIZES)):
        logp=jax.nn.log_softmax(logits[...,OFFSETS[i]:OFFSETS[i+1]],axis=-1)
        lp=lp+jnp.take_along_axis(logp,choices[...,i,None],axis=-1)[...,0]
        ent=ent-jnp.sum(jnp.exp(logp)*logp,axis=-1)
    return lp,ent
