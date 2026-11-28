"""Portable, non-pickle checkpoints; atomic replacement for interruptions."""
import json
import os
from pathlib import Path
import tempfile
import jax
import jax.numpy as jnp
import numpy as np
from tennisrl.policies.network import Network
from .ppo import Adam


def _arrays(prefix,network):
    return {prefix+name:np.asarray(getattr(network,name)) for name in Network._fields}


def _network(archive,prefix):
    return Network(*(jnp.asarray(archive[prefix+name]) for name in Network._fields))


def save(path,params,optimizer,bank,key,metadata):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    payload={}
    for prefix,tree in (("params_",params),("adam_m_",optimizer.first),
                        ("adam_v_",optimizer.second),("bank_",bank)):
        payload.update(_arrays(prefix,tree))
    payload["adam_count"]=np.asarray(optimizer.count)
    payload["key"]=np.asarray(jax.random.key_data(key))
    payload["metadata"]=np.asarray(json.dumps(metadata,sort_keys=True))
    # np.savez writes to the open file, then rename; prior checkpoint remains
    # valid unless the write completed.
    fd,tmp=tempfile.mkstemp(prefix=".checkpoint-",suffix=".npz",dir=path.parent)
    try:
        with os.fdopen(fd,"wb") as f:
            np.savez_compressed(f,**payload)
            f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def load(path):
    with np.load(path,allow_pickle=False) as archive:
        meta=json.loads(str(archive["metadata"]))
        return (_network(archive,"params_"),
                Adam(_network(archive,"adam_m_"),_network(archive,"adam_v_"),jnp.asarray(archive["adam_count"])),
                _network(archive,"bank_"),jax.random.wrap_key_data(jnp.asarray(archive["key"])),meta)


def load_policy(path):
    with np.load(path,allow_pickle=False) as archive:
        return _network(archive,"params_"),json.loads(str(archive["metadata"]))


def export_policy(source,destination):
    """Export inference-only NPZ; remove optimizer, RNG and history bank."""
    params,metadata=load_policy(source)
    metadata=dict(metadata,artifact_type="inference_only")
    destination=Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    payload=_arrays("params_",params)
    payload["metadata"]=np.asarray(json.dumps(metadata,sort_keys=True))
    with destination.open("wb") as f:
        np.savez_compressed(f,**payload)
    return destination
