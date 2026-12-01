"""Generic policy-versus-policy tournament runner."""
import jax
import jax.numpy as jnp
from tennisrl.env.state import observe,World
from tennisrl.env.rally import step
from tennisrl.policies import network,grid,scripted
from .rollout import initialize_result,accumulate


def choose(key,policy_id,bank,state,profiles,world,greedy=False):
    """Scripted IDs [0,N_BASELINES); otherwise frozen network index."""
    def baseline(_):
        return scripted.choose(key,policy_id,state,profiles)
    def learned(_):
        params=network.bank_get(bank,jnp.clip(policy_id-scripted.N_BASELINES,0,bank.b1.shape[0]-1))
        obs=observe(state,profiles,state.hitter,world=world)
        logits,_=network.forward(params,obs)
        return grid.sample_logits(key,logits,greedy,params.action_w)[0]
    return jax.lax.cond(policy_id<scripted.N_BASELINES,baseline,learned,operand=None)


def point(key,state,profiles,kinds,bank,world=World(),greedy=False):
    initial=(key,initialize_result(state))
    def cond(carry):
        return ~carry[1].state.done
    def body(carry):
        key,result=carry
        key,k1,k2=jax.random.split(key,3)
        s=result.state
        choice=choose(k1,kinds[s.hitter],bank,s,profiles,world,greedy)
        nxt,info=step(k2,s,grid.decode(choice,s,profiles,world),profiles,world)
        return key,accumulate(result,nxt,info)
    return jax.lax.while_loop(cond,body,initial)[1]


@jax.jit
def batch_points(keys,states,profiles,kinds,bank,world=World(),greedy=False):
    return jax.vmap(lambda k,s,p,b:point(k,s,p,b,bank,world,greedy))(keys,states,profiles,kinds)
