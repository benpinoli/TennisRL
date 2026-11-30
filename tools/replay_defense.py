"""Curated, simulator-verified short point replays from a frozen V8 policy."""
import argparse
import json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from tennisrl.env.state import World, Reason, observe
from tennisrl.env.rally import step
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.evaluation.replay import record_point
from tennisrl.policies import network,grid,scripted
from tennisrl.training.checkpoint import load_policy
from tools.benchmark_rally import profile_pairs
from tools.replay import write_viewer


@jax.jit
def screen(keys,states,profiles,params,world):
    def one(k,s,p):
        def cond(c):return ~c[1].done
        def body(c):
            k,s,n,first_mph,landing,first_stroke=c
            k,k1,k2=jax.random.split(k,3)
            logits,_=network.forward(params,observe(s,p,s.hitter,world=world))
            a=grid.decode(grid.sample_logits(k1,logits,False,params.action_w)[0],s,p)
            nxt,info=step(k2,s,a,p,world)
            first=s.shot_count==0
            return (k,nxt,n+info.launched.astype(jnp.int32),
                    jnp.where(first&info.launched,jnp.linalg.norm(info.launch[3:6])*2.23694,first_mph),
                    jnp.where(first,info.first_landing,landing),
                    jnp.where(first,a.stroke,first_stroke))
        _,f,n,mph,landing,stroke=jax.lax.while_loop(cond,body,
            (k,s,jnp.int32(0),jnp.float32(0),jnp.zeros(3,jnp.float32),jnp.int32(-1)))
        return f.winner,f.reason,f.shot_count,n,mph,landing,stroke
    return jax.vmap(one)(keys,states,profiles)


def describe(case):
    shot=case['shots'][-1];d=shot.get('defense')
    if d:
        if d['ever_prepared'] and d['prepared_but_timing_blocked']:
            why='A prepared strike window existed but the forecast timing gate blocked at least one such window.'
        elif d['ever_matched'] and not d['ever_prepared']:
            why='The ball entered an eligible strike shell, but racket preparation was never sufficient.'
        elif d['forecast_found'] and not d['ever_matched']:
            why='The forecast predicted a feasible intercept, but the actual trajectory never entered a receiver strike shell. Inspect positioning and the planned intercept.'
        elif not d['forecast_found']:
            why='The receiver forecast found no feasible intercept from this starting position. The mark shows its fallback, not a guaranteed catch.'
        elif not d['ever_matched']:
            why='The ball never entered an eligible receiver strike shell.'
        else:why='Inspect the receiver timing and strike-shell diagnostic.'
        return why+' This is a simulator diagnosis, not evidence that a real professional would fail.'
    return ("The previous shot was returned to a contact state, but the next stroke failed to launch. "
            f"Selected stroke: {shot['stroke']}; racket feasible: {'yes' if shot['racket_feasible'] else 'no'}; "
            f"modeled random miss probability {shot['failure_prob']*100:.1f}%. "
            "Inspect preparation margins and the shot timeline; the miss probability alone does not identify the cause.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
    p.add_argument('--json',required=True,type=Path);p.add_argument('--n',type=int,default=512)
    p.add_argument('--seed',type=int,default=74129)
    a=p.parse_args();params,meta=load_policy(a.model)
    world=World(max_shots=24,lateral_noise_model=int(meta['config'].get('geometry_version',7)>=8),split_step_mode=meta['config'].get('split_step_mode',0))
    profiles=profile_pairs(a.seed+1000,a.n)
    k1,k2=jax.random.split(jax.random.key(a.seed))
    states=sample_batch(jax.random.split(k1,a.n),profiles,world,.05,.65,1)
    keys=jax.random.split(k2,a.n)
    winner,reason,attempts,launches,mph,landing,stroke=map(np.asarray,screen(keys,states,profiles,params,world))
    receivers=1-np.asarray(states.hitter)
    receiver_pos=np.asarray(states.positions)[np.arange(a.n),receivers]
    dist=np.linalg.norm(landing[:,:2]-receiver_pos,axis=1)
    no_return=(reason==int(Reason.DOUBLE_BOUNCE))&(attempts==1)&(launches==1)
    moderate=no_return&(mph>=40)&(mph<=65)
    centered=moderate&(np.abs(receiver_pos[:,1])<=1.3)&(np.abs(receiver_pos[:,0])>=8.5)
    fast=no_return&((stroke==0)|(stroke==1))
    two=(reason==int(Reason.MISSED_CONTACT))&(attempts==2)&(launches==1)
    print('Screened',a.n,'mean attempts',attempts.mean(),'one-shot winners',no_return.sum(),
          '80mph+',int((fast&(mph>=80)).sum()),'centered moderate',centered.sum(),'two-shot misses',two.sum(),flush=True)
    bank=network.bank_from(params,1);kinds=jnp.full(2,scripted.N_BASELINES,jnp.int32)
    cases=[];used=set();cache={}
    def get(i):
        if i not in cache:
            s=jax.tree.map(lambda x:x[i],states);pr=jax.tree.map(lambda x:x[i],profiles)
            try:cache[i]=record_point(keys[i],s,pr,kinds,bank,world,defense_diagnostics=True)
            except (AssertionError,RuntimeError,ValueError) as e:print('Rejected replay',i,str(e)[:160],flush=True);cache[i]=None
        return cache[i]
    specs=[
        ('Fast forehand · short reaction window',sorted(np.flatnonzero(fast),key=lambda i:-mph[i]),'fast'),
        ('Moderate ball · receiver near baseline center',sorted(np.flatnonzero(centered),key=lambda i:dist[i]),'center'),
        ('Exposed receiver · chasing into open court',sorted(np.flatnonzero(moderate),key=lambda i:-dist[i]),'exposed'),
        ('Return reached · next stroke misses contact',sorted(np.flatnonzero(two),key=lambda i:-mph[i]),'miss'),
    ]
    for title,indices,mode in specs:
        found=None;fallback=None
        for idx in indices[:80]:
            if idx in used:continue
            c=get(idx)
            if c is None:continue
            if mode=='miss':
                if len(c['shots'])!=2 or c['reason']!='MISSED_CONTACT' or c['shots'][-1]['launched']:continue
            elif len(c['shots'])!=1 or c['reason']!='DOUBLE_BOUNCE':continue
            if mode=='fast' and c['shots'][0]['stroke'] not in ('Forehand','Backhand'):continue
            if mode=='center' and not c['shots'][0]['defense']['forecast_found']:
                if fallback is None:fallback=(idx,c)
                continue
            if mode=='exposed' and c['shots'][0]['defense']['forecast_found']:
                if fallback is None:fallback=(idx,c)
                continue
            found=(idx,c);break
        if found is None:found=fallback
        if found is None:raise RuntimeError('No verified replay for '+title)
        idx,c=found;used.add(idx)
        c['title']=title
        if mode=='fast':c['title']=c['shots'][0]['stroke']+' · fast unreturned attack'
        c.update(seed=a.seed,selected_from=a.n,selection=f'Curated {mode} example, candidate {idx+1}/{a.n}; mixed-prior screen mean {attempts.mean():.2f} attempts',
                 profile_labels=['Synthetic player A','Synthetic player B'],policy_labels=[f"Racket V{meta['config'].get('geometry_version',8)} · {meta['cumulative_points']:,} points"]*2,
                 surface='hard',checkpoint_points=meta['cumulative_points'],noise_scale=1.,defense_note=describe(c))
        cases.append(c)
        print('Saved',c['title'],'attempts',len(c['shots']),'launch mph',[round((s['launch_speed'] or 0)*2.23694,1) for s in c['shots']],
              'duration',round(c['duration'],2),c['defense_note'],flush=True)
        a.json.parent.mkdir(parents=True,exist_ok=True);a.json.write_text(json.dumps(cases,indent=2,allow_nan=False)+'\n')
        write_viewer(a.out,cases)
if __name__=='__main__':main()
