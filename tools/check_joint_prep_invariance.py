"""Prove legacy preparation table has no influence on joint-witness execution."""
import argparse,json
from pathlib import Path
import numpy as np
import jax,jax.numpy as jnp
from tennisrl.env.state import World,stack_profiles,sample_state
from tennisrl.env.action import Action
from tennisrl.players import contact_map as cm,racket
from tennisrl.players.profiles import sample_population
from tools.audit_short_preparation import one

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('library','short','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();raw=json.load(open(a.library));rows=json.load(open(a.short))['rows'];m=jax.tree.map(jnp.asarray,cm.load(a.library,joint_timing_difficulty=True));w=World(contact_map=m);_,pop=sample_population(1051,44)
    used=set();cases=[]
    for r in sorted(rows,key=lambda x:x['fastest_matching_window_s']):
        if r['profile'] in used:continue
        used.add(r['profile']);pr=pop[raw['profile_ids'][r['profile']]];profiles=stack_profiles(pr,pr);depth=r['depth_m'];origin=racket.ready_pose(pr.body,jnp)
        s=sample_state(jax.random.key(121+r['profile']),profiles,w._replace(contact_map=None),0.,0.,1)
        s=s._replace(hitter=jnp.int32(0),positions=jnp.array([[-depth,0.],[8.,0.]]),velocities=jnp.zeros((2,2)),readiness=jnp.zeros(2),preparation_window=jnp.float32(r['window_s']),pressure=jnp.zeros(2),fatigue=jnp.zeros((2,4)),racket_origins=jnp.stack((origin,origin)),incoming_bounces=jnp.int32(r['family']!=5),ball=jnp.asarray(np.r_[np.array([-depth,0.,0.])+r['contact'],[-r['incoming_mps'],0.,-.6],[0.,100.,0.]],jnp.float32))
        act=Action(jnp.array([7.,0.]),jnp.float32(.5),jnp.array([0.,-.4 if r['family']==2 else .4,0.]),jnp.int32(r['family']),jnp.array([-8.,0.]))
        def changed(value):return profiles._replace(strokes=profiles.strokes._replace(preparation=jnp.full_like(profiles.strokes.preparation,value)))
        results=[]
        for world in (w,w._replace(contact_map=m._replace(joint_timing_difficulty=jnp.bool_(False)))):
            low,le=jax.device_get(one(jax.random.key(42),s,act,changed(.01),world));high,he=jax.device_get(one(jax.random.key(42),s,act,changed(1.5),world))
            assert low and high
            fields=('launch','preparation','racket_preparation','difficulty','failure_prob','missed','workload','recovery_delay')
            differences={f:float(np.max(np.abs(np.asarray(getattr(le,f),float)-np.asarray(getattr(he,f),float)))) for f in fields}
            results.append(dict(differences=differences,low_failure=float(le.failure_prob),high_failure=float(he.failure_prob),low_preparation=float(le.preparation),high_preparation=float(he.preparation)))
        assert all(v<1e-6 for v in results[0]['differences'].values())
        assert abs(results[0]['low_preparation']-r['fastest_matching_window_s'])<1e-5
        cases.append(dict(profile=r['profile'],family=r['family'],available=r['window_s'],joint=results[0],legacy_penalty=results[1]))
        print('profile',r['profile'],'invariant',flush=True)
    a.out.write_text(json.dumps(dict(complete=True,scope='Frozen exact body contact, changed every legacy prep table entry from .01s to 1.5s, same noise and incoming state. Joint mode must be invariant; legacy penalty is control.',cases=cases),indent=2)+'\n')
if __name__=='__main__':main()
