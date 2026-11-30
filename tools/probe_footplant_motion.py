"""Exact substep diagnostics on selected V12 replay launches and follow-up shots."""
import argparse,json
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from tennisrl.env.state import World,observe,stack_profiles
from tennisrl.env.rally import _stage_attempt,_stage_flight,simulate_exchange
from tennisrl.training import controller as c,checkpoint
from tennisrl.policies import network,grid
from tennisrl.players.profiles import sample_population
from tennisrl.evaluation.rollout import sample_batch
from tools.train import sample_pair_batch

@jax.jit
def prepare(key,s,p,tactics,controller,world,forced):
    key,kt,kp=jax.random.split(key,3)
    logits,_=network.forward(tactics,observe(s,p,s.hitter,world=world));choice=grid.sample_logits(kt,logits,False,tactics.action_w)[0]
    a=grid.decode(choice,s,p);ok,st,k2,fb,inf=_stage_attempt(kp,s,a,p,world)
    x=c.features(st,inf.launch,p,world);logits,_=c.forward(controller,x)
    intent=jax.random.categorical(jax.random.fold_in(kp,421),logits).astype(jnp.int32);intent=jnp.where(forced>=0,forced,intent)
    return key,a,ok,st,k2,inf,intent

@jax.jit
def record(k2,st,a,p,world,inf,intent):
    return simulate_exchange(inf.launch,st,st.hitter,p,a.recovery*(1-2*st.hitter),world,k2,record=True,intent=intent)

flight=jax.jit(_stage_flight)
def process(st,a,k2,inf,intent,profiles,world):
    e,trace=jax.device_get(record(k2,st,a,profiles,world,inf,intent))
    nxt,i=jax.device_get(flight(k2,st,a,profiles,world,inf,intent))
    # Strict recorded/unrecorded consistency; reject rather than loosen.
    for name in ('ball','positions','velocities','fatigue'):
        np.testing.assert_allclose(getattr(e,name),getattr(nxt,name),atol=.002,rtol=2e-5)
    assert e.contact==i.contact and e.steps==i.physics_steps
    n=int(e.steps)+1;tt=np.asarray(trace.time[:n]);pos=np.asarray(trace.positions[:n]);vel=np.asarray(trace.velocities[:n]);h=int(st.hitter);r=1-h
    speed=np.linalg.norm(vel,axis=2);v0=vel[0,h];j=np.argmin(abs(tt-min(.20,tt[-1])));dv=np.linalg.norm(np.diff(vel[:,r],axis=0),axis=1)
    early=(tt[1:]<.6)
    v=np.linalg.norm(v0);d=(pos[j,h]-pos[0,h])@v0/max(v,1e-9)
    return dict(contact=bool(e.contact),duration=float(e.time),receiver_contact_mps=float(speed[-1,r]) if e.contact else None,
         receiver_max_step_dv_mps=float(np.max(dv[early])) if early.any() else None,
         hitter_speed_pre_mps=float(v),hitter_first_step_dv_mps=float(np.linalg.norm(vel[1,h]-vel[0,h])) if n>1 else None,
         hitter_speed_at_0p2_mps=float(speed[j,h]),hitter_projected_displacement_0p2_m=float(d),
         receiver_settled_last160ms_share=float(np.mean(speed[tt>=tt[-1]-.16,r]<.75)) if e.contact else None,
         samples=dict(time=tt.tolist(),receiver_speed=speed[:,r].tolist(),hitter_speed=speed[:,h].tolist())),nxt

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',type=Path,required=True);p.add_argument('--tactics',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--modes',nargs='+',type=int,default=[0,1,2,3]);a=p.parse_args()
    ctrl,meta=checkpoint.load_policy(a.model);tactics,_=checkpoint.load_policy(a.tactics)
    _,profiles=sample_population(1051,44);pop=stack_profiles(*profiles);world=World(max_shots=24,split_step_mode=4,run_through_mode=1)
    kp,ks,kk=jax.random.split(jax.random.key(77319),3);pairs=sample_pair_batch(kp,pop,jnp.zeros(384,jnp.int32));states=sample_batch(jax.random.split(ks,384),pairs,world,coverage=1);keys=jax.random.split(kk,384)
    rows=[]
    for index in (308,377,378,302,372,172):
        state=jax.tree.map(lambda x:x[index],states);pr=jax.tree.map(lambda x:x[index],pairs);key=keys[index]
        for shot in (1,2):
            key,a1,ok,st,k2,inf,intent=prepare(key,state,pr,tactics,ctrl,world,jnp.int32(-1))
            if not bool(ok):break
            row=dict(index=index,shot=shot,intent=c.LABELS[int(intent)],mph=float(np.linalg.norm(inf.launch[3:6])*2.23694),results={})
            h=int(st.hitter);r=1-h
            try:
                for mode in a.modes:
                    v,nxt=process(st,a1,k2,inf,intent,pr,world._replace(footwork_experiment=mode,footwork_side=(h if mode in (2,4) else r)))
                    row['results'][str(mode)]=v
                    if mode==0:baseline=nxt
                rows.append(row);print(index,shot,'contact',[v['contact'] for v in row['results'].values()],'receiver speed',[v['receiver_contact_mps'] for v in row['results'].values()],flush=True)
            except (AssertionError,ValueError) as e:print('rejected',index,shot,str(e)[:180],flush=True);break
            state=baseline
            if bool(state.done):break
    # Test pre-contact braking on a forced settled intent separately from learned run.
    for index in ((308,378,172) if 2 in a.modes else ()):
        s=jax.tree.map(lambda x:x[index],states);pr=jax.tree.map(lambda x:x[index],pairs)
        key,a1,ok,st,k2,inf,intent=prepare(keys[index],s,pr,tactics,ctrl,world,jnp.int32(7))
        if not bool(ok):continue
        row=dict(index=index,shot=1,intent='forced_balanced_settle',mph=float(np.linalg.norm(inf.launch[3:6])*2.23694),results={})
        try:
            for mode in (0,2):
                v,_=process(st,a1,k2,inf,intent,pr,world._replace(footwork_experiment=mode,footwork_side=1-int(st.hitter)))
                row['results'][str(mode)]=v
            rows.append(row);print('preplant',index,[v['receiver_contact_mps'] for v in row['results'].values()],flush=True)
        except (ValueError,AssertionError) as e:print('rejected preplant',index,str(e)[:120],flush=True)
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(dict(checkpoint_points=meta['cumulative_points'],scope='Curated exact V12 replay launches with experimental modes, first flight fixed launch/random draw; modes 2/4 act on hitter post contact, forced settle cases act on receiver',rows=rows),allow_nan=False)+'\n')
    if not rows:raise RuntimeError('No verified cases')
if __name__=='__main__':main()
