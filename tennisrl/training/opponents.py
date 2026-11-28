"""Load immutable opponent policies and explicit restricted-game mixtures."""
import hashlib
import json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from tennisrl.policies import scripted
from .checkpoint import load_policy


def prepare(specs,mixture_path,expected_params):
    names=[x.name.lower() for x in scripted.Baseline]
    models=[];fingerprints={}
    for spec in specs:
        if "=" not in spec:
            raise ValueError("Frozen model must be LABEL=CHECKPOINT")
        label,path=spec.split("=",1)
        if not label or label in names:
            raise ValueError(f"Duplicate or reserved opponent label: {label}")
        params,_=load_policy(path)
        if any(a.shape!=b.shape for a,b in zip(jax.tree.leaves(params),jax.tree.leaves(expected_params))):
            raise ValueError(f"Frozen model {label} architecture mismatch")
        names.append(label);models.append(params)
        fingerprints[label]=hashlib.sha256(Path(path).read_bytes()).hexdigest()
    fixed=jax.tree.map(lambda *a:jnp.stack(a),*models) if models else None
    if mixture_path:
        raw=json.loads(Path(mixture_path).read_text())
        weights=raw.get("column_distribution",raw)
        if not isinstance(weights,dict) or any(label not in names for label in weights):
            raise ValueError("Mixture labels must be scripted names or loaded frozen-model labels")
        probabilities=np.array([weights.get(n,0.) for n in names],float)
    else:
        probabilities=np.array([1. if i!=int(scripted.Baseline.RANDOM) else 0.
                                for i in range(len(names))],float)
    if not np.all(np.isfinite(probabilities)) or (probabilities<0).any() or probabilities.sum()<=0:
        raise ValueError("Mixture weights must be nonnegative finite and nonzero")
    probabilities/=probabilities.sum()
    return names,fixed,jnp.asarray(probabilities,jnp.float32),fingerprints
