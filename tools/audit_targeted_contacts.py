"""Matched frozen-policy diagnostic on exact prepared central contact states.

Enriched for legal direct trajectories. NOT an independent estimate of how
often these states occur or how much expanding shells helps in real tennis.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from tennisrl.env.state import World,stack_profiles,sample_state
from tennisrl.players.profiles import sample_population
from tennisrl.players import contact_map,racket
from tennisrl.training import joint,checkpoint
from tennisrl.policies import network
from tools.audit_contact_map import summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('library','direct','tactics','controller','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();d=json.load(open(a.library));m=jax.tree.map(jnp.asarray,contact_map.load(a.library));direct=json.load(open(a.direct));assert direct['complete']
    t,_=checkpoint.load_policy(a.tactics);c,_=checkpoint.load_policy(a.controller);tb=network.bank_from(t,1);cb=network.bank_from(c,1)
    _,pop=sample_population(1051,44);world=World(max_shots=24,split_step_mode=4,run_through_mode=1,footwork_experiment=6)
    candidates=[r for r in direct['rows'] if r.get('legal_landing') and not r['legacy_accepts']];rng=np.random.default_rng(97520);rng.shuffle(candidates)
    cases=candidates[:64];assert len(cases)==64
    states=[];pairs=[]
    for i,r in enumerate(cases):
        pr=pop[d['profile_ids'][r['profile']]];profiles=stack_profiles(pr,pr);pairs.append(profiles)
        s=sample_state(jax.random.key(i+97421),profiles,world,0.,0.,1);depth=r['depth_m'];pos=np.array([-depth,0.,0.]);ball=jnp.array(np.r_[pos+np.asarray(r['contact']),[-r['incoming_mps'],0.,-.6],[0.,100.,0.]],jnp.float32)
        s=s._replace(ball=ball,hitter=jnp.int32(0),positions=jnp.array([[-depth,0.],[8.,0.]]),velocities=jnp.zeros((2,2)),readiness=jnp.zeros(2),preparation_window=jnp.float32(.85),pressure=jnp.zeros(2),fatigue=jnp.zeros((2,4)),racket_origins=jnp.stack((racket.ready_pose(pr.body,jnp),racket.ready_pose(pr.body,jnp))),incoming_bounces=jnp.int32(r['family']!=5))
        states.append(s)
    stack=lambda x:jax.tree.map(lambda *v:jnp.stack(v),*x)
    states=stack(states);pairs=stack(pairs);sides=jnp.zeros(64,jnp.int32);opponents=jnp.zeros_like(sides)
    res=[]
    for w in (world,world._replace(contact_map=m,contact_map_side=0)):
        start=time.perf_counter()
        f,tr=jax.device_get(joint.collect(jax.random.key(97531),t,c,tb,cb,t,c,states,pairs,sides,opponents,w,24,8))
        row=summary(f,tr,np.asarray(sides));row['initial_launches']=int(tr[2].launched[0].sum());row['initial_witness_attempts']=int(tr[2].witness_attempt[0].sum());row['initial_contacts']=int(tr[2].contact[0].sum());row['seconds']=time.perf_counter()-start
        res.append(row);print(row,flush=True)
    a.out.write_text(json.dumps(dict(complete=True,scope=__doc__,control=res[0],expanded=res[1],cases=cases),indent=2)+'\n')
if __name__=='__main__':main()
