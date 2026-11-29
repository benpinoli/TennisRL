"""Interpretable additive contextual multinomial policy.

No hidden layers. Each active named categorical feature contributes an
additive coefficient to the logits of the seven action heads. Inputs use
the racket-v4 101-dimensional observation schema (see env.state.observe).
"""
import jax
import jax.numpy as jnp

# Each feature has categorical bins. Interactions are explicit, not learned
# representations. These labels align exactly with the feature vector.
GROUPS=(
    ("contact_side",("forehand","backhand")),
    ("height",("low","waist","shoulder","overhead")),
    ("incoming_speed",("slow","medium","fast")),
    ("incoming_spin",("backspin","flat","topspin")),
    ("own_depth",("net","midcourt","baseline")),
    ("opponent_depth",("net","midcourt","baseline")),
    ("opponent_lateral",("right","center","left")),
    ("opponent_lateral_velocity",("rightward","stationary","leftward")),
    ("own_speed",("settled","moving","sprinting")),
    ("leg_fatigue",("low","medium","high")),
    ("arm_fatigue",("low","medium","high")),
    ("coordination_fatigue",("low","medium","high")),
    ("endurance_fatigue",("low","medium","high")),
    ("pressure",("low","high")),
    ("surface_restitution",("low","medium","high")),
    ("prep_window",("compact","partial","full")),
    ("vertical_ball_velocity",("falling","near_apex","rising")),
    ("racket_origin_side",("opposite","neutral","same")),
    ("racket_speed_cap",("low","medium","high")),
    ("stroke_speed_cap",("low","medium","high")),
)
INTERACTIONS=((0,1),(1,2),(6,7),(0,10),(2,8),(5,6),(0,15),(1,15),(1,16),(15,17),(15,18))
FEATURE_NAMES=tuple(f"{name}={v}" for name,values in GROUPS for v in values)+tuple(
    f"{GROUPS[a][0]}={va} & {GROUPS[b][0]}={vb}"
    for a,b in INTERACTIONS for va in GROUPS[a][1] for vb in GROUPS[b][1])
BASE_FEATURE_NAMES=FEATURE_NAMES
STROKE_MARGIN_NAMES=("forehand","backhand","slice","drop","lob","volley","half_volley","overhead","flick","runaround")
FEATURE_NAMES=BASE_FEATURE_NAMES+tuple("prep_margin_"+k for k in STROKE_MARGIN_NAMES)+( "incoming_bounced", )
N_FEATURES=len(FEATURE_NAMES)

def feature_count(obs_dim):
    if obs_dim==101:return len(BASE_FEATURE_NAMES)
    if obs_dim==111:return N_FEATURES
    raise ValueError(f"Unsupported observation dimension {obs_dim}")


def _bin(x,thresholds):
    return jnp.sum(x[...,None]>=jnp.asarray(thresholds),axis=-1).astype(jnp.int32)


def features(obs):
    """Return one-hot feature groups and selected transparent interactions."""
    z=obs[...,2]*3.
    height=obs[...,33]*2.
    incoming=obs[...,3:6]*30.
    # Canonical ball moves toward -x before contact; projected topspin.
    horiz=incoming[...,:2]
    axis=jnp.stack((-horiz[...,1],horiz[...,0]),axis=-1)
    spin=jnp.sum(obs[...,6:8]*400.*axis/jnp.maximum(jnp.linalg.norm(axis,axis=-1,keepdims=True),1e-8),axis=-1)*60/(2*jnp.pi)
    hand=obs[...,41]
    rel_y=(obs[...,1]-obs[...,10])*5.
    ids=[
        (-hand*rel_y<0).astype(jnp.int32),
        _bin(z/jnp.maximum(height,.1),(.42,.80,1.05)),
        _bin(jnp.linalg.norm(incoming,axis=-1),(12.,22.)),
        _bin(spin,(-800.,800.)),
        _bin(-obs[...,9]*12.,(4.,8.)),
        _bin(obs[...,11]*12.,(4.,8.)),
        _bin(obs[...,12]*5.,(-1.6,1.6)),
        _bin(obs[...,16]*8.,(-.7,.7)),
        _bin(jnp.linalg.norm(obs[...,13:15]*8.,axis=-1),(1.,4.)),
        *[_bin(obs[...,i],(.30,.65)) for i in range(17,21)],
        _bin(obs[...,27],(.6,)),
        _bin(obs[...,90],(.74,.84)),
        _bin(obs[...,30],(.25,.43)),
        _bin(incoming[...,2],(-1.,1.)),
        _bin(obs[...,96]*1.5*jnp.sign(rel_y),(-.20,.20)),
        _bin(obs[...,98]*35.,(30.,34.)),
        _bin(jnp.where(-hand*rel_y>=0,obs[...,46],obs[...,47])*45.,(37.,43.)),
    ]
    onehots=[jax.nn.one_hot(i,len(g[1]),dtype=obs.dtype) for i,g in zip(ids,GROUPS)]
    # Shape (..., categories_a*categories_b), exactly ordered as labels.
    products=[(onehots[a][..., :,None]*onehots[b][...,None,:]).reshape(obs.shape[:-1]+(-1,))
              for a,b in INTERACTIONS]
    base=jnp.concatenate((*onehots,*products),axis=-1)
    if obs.shape[-1]==101:return base
    # Continuous signed time margins, scaled but never binned; bounce status
    # distinguishes groundstroke from volley. No hard-coded preference.
    margins=jnp.clip(obs[...,101:111]/.5,-2.,2.)
    return jnp.concatenate((base,margins,obs[...,29:30]),axis=-1)
