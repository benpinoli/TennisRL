"""Curated full V14 points, using final joint tactical and movement weights on both players."""
import argparse,json
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from tennisrl.training import controller as c,checkpoint
from tennisrl.env.state import World,observe,stack_profiles,Reason
from tennisrl.env.rally import _stage_attempt,_stage_flight
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.evaluation.replay import record_point
from tennisrl.policies import network,grid,scripted
from tennisrl.players.profiles import sample_population
from tools.train import sample_pair_batch
from tools.replay import write_viewer

@jax.jit
def screen(keys,states,profiles,tactics,controller,world):
    def one(k,s,p):
        _,kt,kp=jax.random.split(k,3)
        logits,_=network.forward(tactics,observe(s,p,s.hitter,world=world))
        choice=grid.sample_logits(kt,logits,False,tactics.action_w)[0]
        action=grid.decode(choice,s,p)
        ok,st,k2,fb,inf=_stage_attempt(kp,s,action,p,world)
        x=c.features(st,inf.launch,p,world);logits,_=c.forward(controller,x)
        intent=jax.random.categorical(jax.random.fold_in(kp,421),logits).astype(jnp.int32)
        def fly(mode):
            nxt,info=_stage_flight(k2,st,action,p,world,inf,mode)
            r=1-s.hitter;delta=nxt.positions[r]-s.positions[r]
            return jnp.stack((info.contact,info.duration,jnp.linalg.norm(nxt.velocities[r]),delta[0]*(2*r-1),jnp.abs(delta[1]),jnp.linalg.norm(delta),nxt.reason))
        return ok,intent,jax.lax.cond(ok,lambda _:fly(jnp.int32(0)),lambda _:jnp.zeros(7),None),jax.lax.cond(ok,lambda _:fly(intent),lambda _:jnp.zeros(7),None),jnp.linalg.norm(inf.launch[3:6])*2.23694
    return jax.vmap(one)(keys,states,profiles)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',type=Path,required=True);p.add_argument('--tactics',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--json',type=Path,required=True);p.add_argument('--seed',type=int,default=88421);p.add_argument('--n',type=int,default=512);a=p.parse_args()
    controller,meta=checkpoint.load_policy(a.model);tactics,tm=checkpoint.load_policy(a.tactics)
    cfg=meta['config'];assert cfg.get('run_through_mode')==1 and cfg.get('geometry_version')==14
    assert meta['cumulative_points']==tm['cumulative_points']==1000064 and cfg==tm['config']
    _,profiles=sample_population(1051,44);pop=stack_profiles(*profiles)
    world=World(max_shots=24,split_step_mode=cfg["split_step_mode"],run_through_mode=1,footwork_experiment=cfg["footwork_experiment"])
    kp,ks,kk=jax.random.split(jax.random.key(a.seed),3)
    pairs=sample_pair_batch(kp,pop,jnp.zeros(a.n,jnp.int32));states=sample_batch(jax.random.split(ks,a.n),pairs,world,coverage=1)
    keys=jax.random.split(kk,a.n)
    ok,intent,base,learned,mph=map(np.asarray,screen(keys,states,pairs,tactics,controller,world))
    ret=ok&(learned[:,0]>0);miss=ok&(learned[:,0]==0)&(learned[:,6]==int(Reason.DOUBLE_BOUNCE));gain=ret&(base[:,0]==0)
    print('screen',int(ok.sum()),'launches',int(ret.sum()),'contacts',int(gain.sum()),'gained',flush=True)
    print('speed/disp of contacts',np.quantile(learned[ret,2],[0,.25,.5,.75,1]),np.quantile(learned[ret,5],[0,.25,.5,.75,1]),flush=True)
    specs=[
        ('Fast wide chase · running return',np.flatnonzero(ret&(learned[:,4]>=1.)&(learned[:,2]>2.)),lambda i:-(mph[i]+8*learned[i,4])),
        ('Forward interception · cuts off the ball',np.flatnonzero(ret&(learned[:,3]<-.7)),lambda i:learned[i,3]),
        ('Settled return · early preparation',np.flatnonzero(ret&(learned[:,2]<.75)),lambda i:learned[i,2]),
        ('Fast attack · defense fails',np.flatnonzero(miss),lambda i:-mph[i]),
        ('Rescued contact · fixed controller would miss',np.flatnonzero(gain),lambda i:-(learned[i,2]+learned[i,4]))]
    bank=network.bank_from(tactics,1);kinds=jnp.full(2,scripted.N_BASELINES,jnp.int32);cases=[];used=set();cache={}
    def get(i):
        i=int(i)
        if i in cache:return cache[i]
        s=jax.tree.map(lambda x:x[i],states);pr=jax.tree.map(lambda x:x[i],pairs)
        try:
            case=record_point(keys[i],s,pr,kinds,bank,world,defense_diagnostics=True,controller_params=controller,controller_side=-2)
            shot=case['shots'][0];ref=learned[i];contact=ref[0]>0
            assert (shot['receiver_contact_speed_mps'] is not None)==contact
            if contact:np.testing.assert_allclose(shot['receiver_contact_speed_mps'],ref[2],atol=.03)
            np.testing.assert_allclose(shot['duration'],ref[1],atol=.012)
            assert abs(shot['launch_speed']*2.23694-mph[i])<.05
            assert shot['receiver_intent']==c.LABELS[int(intent[i])]
            assert all(not sh['launched'] or sh['racket_speed']<=sh['racket_limit']+.001 for sh in case['shots'])
            cache[i]=case;return case
        except (ValueError,AssertionError,RuntimeError) as e:print('rejected',i,str(e)[:140],flush=True);cache[i]=None;return None
    def save(i,case,title):
        shot=case['shots'][0];n=sum(s['launched'] for s in case['shots']);rr=learned[i]
        note=f"First launch {mph[i]:.1f} mph; receiver moved {rr[5]:.2f} m ({rr[4]:.2f} m lateral, {rr[3]:+.2f} m toward own baseline). "
        note+=f"Contact at {rr[2]*2.23694:.1f} mph player speed." if rr[0] else "No contact."
        note+=" Both players use final V14 tactical and movement weights. "
        note+=f"Default intercept intent under V14 mechanics {'would return' if base[i,0] else 'would not return'} the identical first ball."
        case.update(title=f'{title} · {n} shot'+('s' if n!=1 else ''),seed=a.seed,selected_from=a.n,selection=f'Curated case {i+1}/{a.n} · native 1M-point V14',profile_labels=['Synthetic A','Synthetic B'],
          policy_labels=[f'V14 joint policy ({tm["cumulative_points"]:,} additional points)']*2,surface='hard',checkpoint_points=meta['cumulative_points'],noise_scale=1.,split_step_mode=4,defense_note=note)
        cases.append(case);used.add(i);print('verified',title,i,'shots',n,'speed',round(float(mph[i]),1),'run speed',round(float(rr[2]*2.23694),1),'displacement',round(float(rr[5]),2),flush=True)
        a.json.parent.mkdir(parents=True,exist_ok=True);a.json.write_text(json.dumps(cases,allow_nan=False)+'\n');write_viewer(a.out,cases)
    for title,ids,order in specs:
        for i in sorted(ids,key=order)[:18]:
            if i in used:continue
            case=get(i)
            if case is not None:save(i,case,title);break
    # Seek an additional several-shot exchange, without claiming a representative rally length.
    candidates=list(np.flatnonzero(ret));rng=np.random.default_rng(a.seed);rng.shuffle(candidates)
    best=None
    for i in candidates[:60]:
        if i in used:continue
        case=get(i)
        if case is None:continue
        n=sum(s['launched'] for s in case['shots'])
        if best is None or n>best[0]:best=(n,i,case)
        if n>=8:break
    if best and best[0]>=2:save(best[1],best[2],'Extended rally · both joint policies')
    if len(cases)<3:raise RuntimeError('Fewer than three verified replays')
if __name__=='__main__':main()
