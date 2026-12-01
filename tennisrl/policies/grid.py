"""A factorized action grid; tactical spatial/pace/recovery choices remain free."""
import jax
import jax.numpy as jnp
from tennisrl.env.action import Action, preferred_stroke
from tennisrl.env.state import get_profile,World
from tennisrl.players.profiles import Stroke
from tennisrl.players import strike_zone,racket,contact_map,functional
from tennisrl.players.fatigue import effective_fatigue

# Inclusive choice counts for independent categorical heads.
DEPTH=jnp.array([3.2,5.8,8.2,10.4],jnp.float32)
LATERAL=jnp.array([-3.35,-1.7,0.,1.7,3.35],jnp.float32)
PACE=jnp.array([.22,.48,.74,.95],jnp.float32)
SPIN=jnp.array([[0.,0.,0.],[0.,.40,0.],[0.,.82,0.],
                [0.,-.75,0.],[0.,.25,-.65],[0.,.25,.65]],jnp.float32)
# -1 = choose mechanically appropriate stroke. Other options are specific.
STROKES=jnp.array([-1,int(Stroke.SLICE),int(Stroke.DROP),int(Stroke.LOB),
                   int(Stroke.DEFENSIVE_FLICK),int(Stroke.VOLLEY),int(Stroke.HALF_VOLLEY),int(Stroke.OVERHEAD)],jnp.int32)
RECOVERY_DEPTH=jnp.array([-4.8,-8.,-10.5,-12.2],jnp.float32)
RECOVERY_LATERAL=jnp.array([-2.7,0.,2.7],jnp.float32)
SIZES=(4,5,4,6,8,4,3)
OFFSETS=tuple(sum(SIZES[:i]) for i in range(len(SIZES)+1))
N_LOGITS=sum(SIZES)


def decode(choice,state,profiles,world=None):
    p=get_profile(profiles,state.hitter)
    stroke=STROKES[choice[4]]
    auto=preferred_stroke(state.hitter,p,state.ball,state.positions[state.hitter],state.incoming_bounces)
    cmap=contact_map.for_player(world,state.hitter,jnp) if world is not None else None
    matched,kinds=strike_zone.matching_options(state.positions[state.hitter],state.ball[:3],p.body,state.fatigue[state.hitter],p.handedness,state.hitter,state.incoming_bounces,jnp,p.fatigue,capability=cmap)
    if world is not None and world.functional_mode is not None:
        matched,kinds=functional.matching(world,state.hitter,state.positions[state.hitter],state.ball,p,state.fatigue[state.hitter],state.incoming_bounces,jnp)
    local=racket.local_contact(state.positions[state.hitter],state.ball[:3],state.hitter,jnp)
    imp=effective_fatigue(state.fatigue[state.hitter],p.fatigue,jnp)
    times=jax.vmap(lambda k:functional.timing(world,state.hitter,state.racket_origins[state.hitter],local,p.body,imp,p.strokes,k,p.handedness,jnp))(kinds)
    times=contact_map.ready_vector(times,cmap,p.body,p.handedness,state.racket_origins[state.hitter],imp,jnp)
    ready=matched&(times<=state.preparation_window+1e-5)
    fallback=kinds[jnp.argmax(jnp.where(ready,1.,-1.))]
    auto=jnp.where(jnp.any(ready&(kinds==auto)),auto,jnp.where(jnp.any(ready),fallback,auto))
    stroke=jnp.where(stroke<0,auto,stroke).astype(jnp.int32)
    return Action(jnp.stack((DEPTH[choice[0]],LATERAL[choice[1]])),PACE[choice[2]],
                  SPIN[choice[3]],stroke,
                  jnp.stack((RECOVERY_DEPTH[choice[5]],RECOVERY_LATERAL[choice[6]])))


def random_choice(key):
    keys=jax.random.split(key,len(SIZES))
    return jnp.stack([jax.random.randint(k,(),0,n,dtype=jnp.int32) for k,n in zip(keys,SIZES)])


# Stroke first, then target, pace and spin; all conditional coefficients
# start at zero and are fitted by point-win rewards, not manually set.
ORDER=(4,0,1,2,3,5,6)


def sample_logits(key,logits,greedy=False,action_w=None):
    """Sample an autoregressive categorical joint action, with optional conditioning."""
    keys=jax.random.split(key,len(SIZES))
    choices=[None]*len(SIZES);logs=[];entropies=[]
    context=jnp.zeros_like(logits)
    for i in ORDER:
        head=logits[OFFSETS[i]:OFFSETS[i+1]]+context[OFFSETS[i]:OFFSETS[i+1]]
        logp=jax.nn.log_softmax(head)
        index=jnp.where(greedy,jnp.argmax(head),jax.random.categorical(keys[i],head)).astype(jnp.int32)
        choices[i]=index;logs.append(logp[index]);entropies.append(-jnp.sum(jnp.exp(logp)*logp))
        if action_w is not None:context=context+action_w[OFFSETS[i]+index]
    return jnp.stack(choices),jnp.sum(jnp.stack(logs)),jnp.sum(jnp.stack(entropies))


def conditional_logps(logits,choices,action_w=None):
    """Per-head conditional distributions along the specified action prefix."""
    context=jnp.zeros_like(logits);heads=[None]*len(SIZES)
    for i in ORDER:
        head=logits[...,OFFSETS[i]:OFFSETS[i+1]]+context[...,OFFSETS[i]:OFFSETS[i+1]]
        heads[i]=jax.nn.log_softmax(head,axis=-1)
        if action_w is not None:context=context+action_w[OFFSETS[i]+choices[...,i]]
    return heads


def log_prob(logits,choices,action_w=None):
    """Differentiable log-probability and sampled conditional entropy."""
    lp=0.;ent=0.
    for i,logp in enumerate(conditional_logps(logits,choices,action_w)):
        lp=lp+jnp.take_along_axis(logp,choices[...,i,None],axis=-1)[...,0]
        ent=ent-jnp.sum(jnp.exp(logp)*logp,axis=-1)
    return lp,ent
