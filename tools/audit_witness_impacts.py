"""Exact central contact and passive impact checks for the generated library."""
import argparse,json,time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from tennisrl.env.state import World,stack_profiles,sample_state
from tennisrl.env.action import Action
from tennisrl.env.rally import prepare_attempt
from tennisrl.players.profiles import sample_population
from tennisrl.players import contact_map,racket,strike_zone,joint_impact,contact_witness as cw,articulated_chain as chain
from tennisrl.physics import flight,Event
from tennisrl.physics.core import in_bounds

@jax.jit
def one(key,s,a,p,w):
    _,e,valid,_=prepare_attempt(key,s,a,p,w)
    return valid,e

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--library',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--depths',type=float,nargs='+',default=[2.5,5.,8.]);a=p.parse_args()
    raw=json.load(open(a.library));m=contact_map.load(a.library);mapping=jax.tree.map(jnp.asarray,m);_,pop=sample_population(1051,44)
    world=World(noise_scale=0.,max_shots=24,split_step_mode=4,run_through_mode=1,footwork_experiment=6,contact_map=mapping)
    rows=[];rng=np.random.default_rng(12135)
    for i,pid in enumerate(raw['profile_ids']):
        pr=pop[pid];profiles=stack_profiles(pr,pr);s=sample_state(jax.random.key(i+1),profiles,world._replace(contact_map=None),0.,0.,1)
        s=s._replace(hitter=jnp.int32(0),positions=jnp.array([[-8.,0.],[8.,0.]]),velocities=jnp.zeros((2,2)),readiness=jnp.zeros(2),preparation_window=jnp.float32(.85),pressure=jnp.zeros(2),fatigue=jnp.zeros((2,4)),racket_origins=jnp.stack((racket.ready_pose(pr.body,jnp),racket.ready_pose(pr.body,jnp))))
        # Exact player identity and mirror-frame/ready-state guards.
        right=contact_map.profile(m,pr.body,1,np);left=contact_map.profile(m,pr.body,-1,np)
        for k in range(3):np.testing.assert_allclose(left[k],right[k]*[1,-1,1])
        np.testing.assert_allclose(left[3],right[3]*[-1,1,-1])
        assert contact_map.profile_index(m,pr.body,np)[1]
        assert not contact_map.profile_index(m,pr.body._replace(mass=pr.body.mass+.2),np)[1]
        ready=racket.ready_pose(pr.body,np)
        windows=contact_map.readiness(m,pr.body,pr.handedness,ready,np.zeros(4),np)
        assert np.any(np.isfinite(windows)) and np.all(windows[np.isfinite(windows)]>=.58-1e-6)
        assert not np.any(np.isfinite(contact_map.readiness(m,pr.body,pr.handedness,ready+[.1,0,0],np.zeros(4),np)))
        centers,faces,_,_,_,_,valid,fam=contact_map.profile(m,pr.body,pr.handedness,np)
        for k in np.flatnonzero(valid):
            center=centers[k];q=m.q[i,k];actual=chain.pose(q,pr.body,-1);jp=np.asarray(joint_impact.pose(jnp.asarray(q),pr.body)[5])
            # Independent FK and clearance implementation parity.
            assert np.linalg.norm(actual['head']-jp)<2e-6
            assert abs(cw.clearance(q,pr.body,-1)-float(joint_impact.clearance(jnp.asarray(q),pr.body)))<2e-6
            assert np.linalg.norm(m.J[i,k]@m.dq[i,k]-m.velocity[i,k])<.251
            for bounce in (1,0):
                if bounce==0 and fam[k]==1:continue
                kind=5 if bounce==0 else (2 if fam[k]==0 else 0)
                a1=Action(jnp.array([7.,0.]),jnp.float32(.5),jnp.array([0.,-.4 if kind==2 else .4,0.]),jnp.int32(kind),jnp.array([-8.,0.]))
                for speed in (6.,12.,20.):
                    for depth in a.depths:
                        incoming=jnp.asarray(np.r_[np.array([-depth,0.,0.])+center,[-speed,0.,-.6],[0.,100.,0.]],jnp.float32)
                        state=s._replace(ball=incoming,incoming_bounces=jnp.int32(bounce),positions=jnp.array([[-depth,0.],[8.,0.]]))
                        v,e=jax.device_get(one(jax.random.key(42),state,a1,profiles,world))
                        old,_=strike_zone.matching_options(np.array([-depth,0.]),np.asarray(incoming[:3]),pr.body,np.zeros(4),pr.handedness,0,bounce,np,pr.fatigue)
                        row=dict(profile=i,witness=int(k),contact=center.tolist(),family=kind,depth_m=depth,incoming_mps=speed,legacy_accepts=bool(old.any()),new_valid=bool(v),launched=bool(v and not e.missed),racket_speed=float(e.racket_speed),racket_limit=float(e.racket_limit),outgoing_mph=float(np.linalg.norm(e.launch[3:6])*2.23694))
                        if row['launched']:
                            assert e.racket_speed<=e.racket_limit+1e-4
                            f=flight(np.asarray(e.launch),world.ball,world.air,world.court)
                            row['legal_landing']=bool(f.event==Event.GROUND and in_bounds(f.state[:3],1,world.court,np))
                            row['launch']=np.asarray(e.launch).tolist();row['event']=int(f.event);row['terminal_xyz']=np.asarray(f.state[:3]).tolist()
                        rows.append(row)
        print('profile',i,'rows',len(rows),'launched',sum(r['launched'] for r in rows),'legal',sum(r.get('legal_landing',False) for r in rows),flush=True)
        a.out.write_text(json.dumps(dict(complete=False,rows=rows),indent=2)+'\n')
    a.out.write_text(json.dumps(dict(complete=True,scope='Exact witnessed central positions, stationary/neutral ready pose, full passive impulse, no stochastic miss; not a representative rally prior.',rows=rows),indent=2)+'\n')
if __name__=='__main__':main()
