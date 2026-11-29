"""Portable contact snapshots for controlled counterfactual analysis."""
import json
from pathlib import Path
import jax.numpy as jnp
import numpy as np
from .state import RallyState,Reason,World,validate_state
from tennisrl.players.racket import ready_pose


def from_contact(ball,positions,velocities,fatigue,hitter,profiles,world=World(),
                 readiness=(0.,0.),pressure=(0.,0.),incoming_bounces=1,preparation_window=.5,racket_origins=None):
    """Construct a new contact episode from explicit SI coordinates.

    ball is the 9-vector (angular velocity in rad/s), not a launch command.
    Use physics.make_state to convert RPM if desired. All timing/context
    dimensions can be chosen independently from previous match history.
    """
    f=lambda x:jnp.asarray(x,jnp.float32)
    state=RallyState(f(ball),f(positions),f(velocities),f(fatigue),
                     f(readiness),f(pressure),jnp.int32(hitter),jnp.int32(incoming_bounces),
                     f(preparation_window),jnp.float32(0),jnp.int32(0),jnp.bool_(False),
                     jnp.int32(-1),jnp.int32(Reason.ACTIVE),ready_pose(profiles.body,jnp) if racket_origins is None else f(racket_origins))
    validate_state(state,profiles,world)
    return state


def to_dict(state):
    return {name:np.asarray(getattr(state,name)).tolist() for name in RallyState._fields}


def from_dict(data,profiles,world=World()):
    """Load either complete state or the contact-only required fields."""
    if not set(RallyState._fields).issubset(data):
        return from_contact(data["ball"],data["positions"],data["velocities"],data["fatigue"],
                            data["hitter"],profiles,world,data.get("readiness",(0.,0.)),
                            data.get("pressure",(0.,0.)),data.get("incoming_bounces",1),
                            data.get("preparation_window",.5),data.get("racket_origins"))
    ints={"hitter","incoming_bounces","shot_count","winner","reason"}
    state=RallyState(*(jnp.asarray(data[name],jnp.int32 if name in ints else
                                   (jnp.bool_ if name=="done" else jnp.float32))
                       for name in RallyState._fields))
    validate_state(state,profiles,world)
    return state


def read(path,profiles,world=World()):
    return from_dict(json.loads(Path(path).read_text()),profiles,world)


def write(path,state):
    Path(path).write_text(json.dumps(to_dict(state),indent=2)+"\n")
