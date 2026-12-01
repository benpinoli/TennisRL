"""E35: enumerate functional shot options at recorded E32/E33 contacts.

No noise or tactic preferences in the existence test; actual passive impacts
are independently checked. Fixed finite intent lattice, no landing correction
after collision. Reference flight confirms conservative prefilter candidates.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import jax,jax.numpy as jnp
from tennisrl.env.state import World,stack_profiles,sample_state
from tennisrl.env.action import Action
from tennisrl.env.rally import prepare_attempt
from tennisrl.players import functional,racket
from tennisrl.players.profiles import sample_population
from tennisrl.physics import flight,Event
from tennisrl.physics.core import in_bounds
from tennisrl.players.inverse_impact import batch_flight

@jax.jit
def attempts(state,profiles,actions,world):
    def one(a):
        _,e,v,_=prepare_attempt(jax.random.key(77),state,a,profiles,world)
        return v,e
    return jax.vmap(one)(actions)

def verify_impact(bs,velocity,e,valid,ball,body):
    mask=valid&~e.missed
    if not mask.any():return dict(launches=0,violations=0)
    v0=bs[3:6];w0=bs[6:9];m=ball.mass;I=m*ball.radius**2*ball.inertia_ratio;M=body.racket_effective_mass
    v=e.launch[mask,3:6];w=e.launch[mask,6:9];head=e.racket_velocity[mask];n=e.face_normal[mask];torso=np.r_[velocity,0.]
    j=m*(v-v0);jn=np.sum(j*n,axis=1);jt=j-jn[:,None]*n;r=-ball.radius*n
    si=head-(v0+np.cross(w0,r));head_after=head-j/M;after=head_after-(v+np.cross(w,r))
    er=np.abs(np.sum(after*n,axis=1)+body.racket_restitution*np.sum(si*n,axis=1))
    cone=np.linalg.norm(jt,axis=1)-body.racket_friction*jn
    spin=np.linalg.norm(w-w0-np.cross(r,j)/I,axis=1)
    E=lambda x,y,h:.5*m*np.sum((x-torso)**2,axis=-1)+.5*I*np.sum(y*y,axis=-1)+.5*M*np.sum((h-torso)**2,axis=-1)
    delta=E(v,w,head_after)-E(v0,w0,head);cap=e.racket_speed[mask]-e.racket_limit[mask]
    violation=(jn< -1e-6)|(er>1e-3)|(cone>1e-4)|(spin>1e-2)|(delta>1e-3)|(cap>1e-4)
    return dict(launches=int(mask.sum()),violations=int(violation.sum()),max_restitution_error=float(er.max()),max_cone_error=float(cone.max()),max_spin_error=float(spin.max()),max_energy_delta=float(delta.max()),max_racket_overlimit=float(cap.max()))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--capture',type=Path,required=True);p.add_argument('--profiles',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--mode',type=int,default=2);a=p.parse_args()
    cap=json.load(open(a.capture));raw=json.load(open(a.profiles));assert cap['complete'];_,pop=sample_population(1051,44);states=[s for r in cap['rows'] for s in r['mapped_contact_states']];world=World(noise_scale=0.,functional_mode=a.mode);cache={};rows=[]
    act=[]
    for kind in range(9):
        for depth in (3.2,7.,10.):
            for lateral in (-2.4,0.,2.4):
                for pace in (.2,.55,.85):
                    for spin in (0.,.40,-.60):
                        act.append(Action(np.array([depth,lateral],np.float32),np.float32(pace),np.array([0,spin,0],np.float32),np.int32(kind),np.array([-8.,0.],np.float32)))
    actions=jax.tree.map(lambda *v:jnp.stack(v),*act);start=time.monotonic()
    for i,s in enumerate(states):
        pid=s['profile'];pr=pop[raw['profile_ids'][pid]];profiles=stack_profiles(pr,pr);h=s['receiver'];bs=np.asarray(s['ball']);position=np.asarray(s['position']);v=np.asarray(s['velocity'])
        if pid not in cache:cache[pid]=sample_state(jax.random.key(pid+1100),profiles,world._replace(functional_mode=None),0.,0.,1)
        state=cache[pid]._replace(hitter=jnp.int32(h),ball=jnp.asarray(bs,jnp.float32),positions=jnp.asarray([position if j==h else [7*(1-2*h),0] for j in range(2)],jnp.float32),velocities=jnp.asarray([v if j==h else [0,0] for j in range(2)],jnp.float32),fatigue=jnp.asarray([s['fatigue'] if j==h else [0,0,0,0] for j in range(2)],jnp.float32),racket_origins=jnp.asarray([s['origin'] if j==h else racket.ready_pose(pr.body,np) for j in range(2)],jnp.float32),readiness=jnp.zeros(2),pressure=jnp.zeros(2),preparation_window=jnp.float32(s['window']),incoming_bounces=jnp.int32(s['bounces']))
        valid,e=jax.device_get(attempts(state,profiles,actions,world));launched=valid&(~e.missed);idx=np.flatnonzero(launched);legal=np.zeros(len(act),bool)
        if len(idx):legal[idx]=batch_flight(np.asarray(e.launch)[idx],world,1-2*h)
        ids=np.flatnonzero(legal);verified=[]
        # Exact reference check representative legal options, one per family.
        for kind in np.unique(np.asarray(actions.stroke)[ids]):
            for j in ids[np.asarray(actions.stroke)[ids]==kind]:
                fl=flight(np.asarray(e.launch[j]),world.ball,world.air,world.court)
                if fl.event==Event.GROUND and in_bounds(fl.state[:3],1-2*h,world.court,np):
                    verified.append(dict(kind=int(kind),launch=np.asarray(e.launch[j]).tolist(),landing=np.asarray(fl.state[:3]).tolist(),mph=float(np.linalg.norm(e.launch[j,3:6])*2.23694),rpm=float(np.linalg.norm(e.launch[j,6:9])*60/(2*np.pi)),racket_mps=float(e.racket_speed[j]),preparation_s=float(e.racket_preparation[j])));break
        physical=verify_impact(bs,v,e,valid,world.ball,pr.body)
        row=dict(index=i,profile=pid,state=s,valid=int(valid.sum()),launched=int(launched.sum()),legal_prefilter=int(legal.sum()),verified=verified,physical=physical);rows.append(row)
        if i%10==9 or i==len(states)-1:print(i+1,'/',len(states),'legal',sum(bool(x['verified']) for x in rows),'violations',sum(x['physical']['violations'] for x in rows),'seconds',round(time.monotonic()-start,1),flush=True)
        d=dict(complete=i==len(states)-1,scope='Fixed action lattice, exact recorded incoming, fatigue and movement; no stochastic miss; conservative vectorized flight prefilter and exact reference per stroke, not a population defense rate.',mode=a.mode,states=len(states),actions=len(act),legal_states=sum(bool(x['verified']) for x in rows),rows=rows)
        tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(a.out)
if __name__=='__main__':main()
