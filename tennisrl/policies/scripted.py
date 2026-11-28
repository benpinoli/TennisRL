"""Reproducible baselines, not reward shaping."""
from enum import IntEnum
import jax
import jax.numpy as jnp
from .grid import random_choice


class Baseline(IntEnum):
    SAFE=0
    DEEP=1
    ANGLE=2
    ADAPTIVE=3
    RANDOM=4


N_BASELINES=len(Baseline)


def choose(key,kind,state,profiles):
    """Return factorized action indices for one scripted policy."""
    sign=1-2*state.hitter
    opp=state.positions[1-state.hitter]*sign
    own=state.positions[state.hitter]*sign
    fatigue=jnp.mean(state.fatigue[state.hitter])
    # Canonical lateral index aimed away from opponent, mirror symmetric.
    away=jnp.where(opp[1]>0,0,4).astype(jnp.int32)
    moderate_away=jnp.where(opp[1]>0,1,3).astype(jnp.int32)
    safe=jnp.array([2,2,1,1,0,2,1],jnp.int32)
    deep=jnp.stack([3,moderate_away,2,2,0,2,1]).astype(jnp.int32)
    angle=jnp.stack([1,away,1,1,0,2,1]).astype(jnp.int32)
    # Conventional geometry heuristic: avoid a net opponent by lobbing;
    # when opponent is very deep and hitter close, attempt short slice/drop.
    close=opp[0]<6.
    drop=(opp[0]>10.8)&(own[0]>-8.)
    target_depth=jnp.where(close,3,jnp.where(drop,0,2))
    target_y=jnp.where((jnp.abs(opp[1])>1.)|drop,away,moderate_away)
    target_y=jnp.where(fatigue>.60,2,target_y)
    pace=jnp.where(close,0,jnp.where(drop,0,jnp.where(fatigue>.55,1,2)))
    spin=jnp.where(drop,3,jnp.where(close,1,2))
    stroke=jnp.where(close,3,jnp.where(drop,2,0))
    recover=jnp.where(own[0]>-6.,0,2)
    adaptive=jnp.stack([target_depth,target_y,pace,spin,stroke,recover,1]).astype(jnp.int32)
    return jax.lax.switch(jnp.clip(kind,0,N_BASELINES-1),
                          (lambda _:safe,lambda _:deep,lambda _:angle,
                           lambda _:adaptive,lambda _:random_choice(key)),operand=None)
