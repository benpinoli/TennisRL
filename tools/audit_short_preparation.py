"""Targeted actual impact test at windows below former 0.58s floor."""
import argparse,json
from pathlib import Path
import numpy as np
import jax,jax.numpy as jnp
from tennisrl.env.state import World,stack_profiles,sample_state
from tennisrl.env.action import Action
from tennisrl.env.rally import prepare_attempt
from tennisrl.players.profiles import sample_population
from tennisrl.players import contact_map as cm,racket
from tennisrl.physics import flight,Event
from tennisrl.physics.core import in_bounds

@jax.jit
def one(key,state,a,p,w):
    _,e,v,_=prepare_attempt(key,state,a,p,w);return v,e

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('old','new','direct','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--derived-difficulty',action='store_true');a=p.parse_args();raw=json.load(open(a.new));d=json.load(open(a.direct));assert d['complete'];om=cm.load(a.old,joint_timing_difficulty=False);nm=cm.load(a.new,joint_timing_difficulty=a.derived_difficulty)
    ow=World(noise_scale=0.,max_shots=24,split_step_mode=4,run_through_mode=1,footwork_experiment=6,contact_map=jax.tree.map(jnp.asarray,om));nw=ow._replace(contact_map=jax.tree.map(jnp.asarray,nm));_,pop=sample_population(1051,44)
    rows=[];cache={}
    for r in d['rows']:
        if not r.get('legal_landing'):continue
        i=r['profile'];pr=pop[raw['profile_ids'][i]];b=pr.body;profiles=stack_profiles(pr,pr);origin=racket.ready_pose(b,np);center=np.asarray(r['contact']);bounce=int(r['family']!=5);matches,kinds=cm.match(nm,center,b,pr.handedness,bounce,np)
        t=cm.readiness(nm,b,pr.handedness,origin,np.zeros(4),np);t=float(np.min(np.where(matches&(kinds==r['family']),t,np.inf)))
        if not t<.58-1e-6:continue
        window=(t+.58)/2;depth=r['depth_m']
        if i not in cache:cache[i]=sample_state(jax.random.key(741+i),profiles,ow._replace(contact_map=None),0.,0.,1)
        state=cache[i]
        state=state._replace(hitter=jnp.int32(0),positions=jnp.array([[-depth,0.],[8.,0.]]),velocities=jnp.zeros((2,2)),readiness=jnp.zeros(2),preparation_window=jnp.float32(window),pressure=jnp.zeros(2),fatigue=jnp.zeros((2,4)),racket_origins=jnp.stack((jnp.asarray(origin),jnp.asarray(origin))),incoming_bounces=jnp.int32(bounce),ball=jnp.asarray(np.r_[np.array([-depth,0.,0.])+center,[-r['incoming_mps'],0.,-.6],[0.,100.,0.]],jnp.float32))
        action=Action(jnp.array([7.,0.]),jnp.float32(.5),jnp.array([0.,-.4 if r['family']==2 else .4,0.]),jnp.int32(r['family']),jnp.array([-8.,0.]))
        old,e0=jax.device_get(one(jax.random.key(42),state,action,profiles,ow));v,e=jax.device_get(one(jax.random.key(42),state,action,profiles,nw))
        assert not old
        row=dict(profile=i,contact=center.tolist(),family=r['family'],depth_m=depth,incoming_mps=r['incoming_mps'],window_s=window,fastest_matching_window_s=t,old_valid=bool(old),new_valid=bool(v),launched=bool(v and not e.missed),outgoing_mph=float(np.linalg.norm(e.launch[3:6])*2.23694),racket_speed=float(e.racket_speed),racket_limit=float(e.racket_limit))
        if row['launched']:
            assert e.racket_speed<=e.racket_limit+1e-4
            f=flight(np.asarray(e.launch),nw.ball,nw.air,nw.court);row.update(launch=np.asarray(e.launch).tolist(),legal_landing=bool(f.event==Event.GROUND and in_bounds(f.state[:3],1,nw.court,np)))
        rows.append(row)
        if len(rows)%30==0:print("completed",len(rows),"legal",sum(x.get("legal_landing",False) for x in rows),flush=True)
    assert rows
    d=dict(complete=True,derived_difficulty=a.derived_difficulty,scope='Enriched from V15 legal direct scenarios, exact stationary neutral ready contacts, mid window between faster witness and 0.58; not an incidence estimate.',rows=rows);a.out.write_text(json.dumps(d,indent=2)+'\n')
    print('scenarios',len(rows),'new valid',sum(r['new_valid'] for r in rows),'launches',sum(r['launched'] for r in rows),'legal',sum(r.get('legal_landing',False) for r in rows),flush=True)
if __name__=='__main__':main()
