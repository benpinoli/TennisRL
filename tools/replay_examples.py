"""Curated short and extended native-world replays from a saved policy."""
import argparse,json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from tennisrl.env.state import World,Reason
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.evaluation.replay import record_point
from tennisrl.policies import scripted,network
from tennisrl.training.checkpoint import load_policy
from tools.benchmark_rally import profile_pairs
from tools.replay import write_viewer
from tools.replay_defense import screen,describe


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
    p.add_argument('--json',required=True,type=Path);p.add_argument('--n',type=int,default=512)
    p.add_argument('--seed',type=int,default=85319);a=p.parse_args()
    params,meta=load_policy(a.model);cfg=meta['config'];version=cfg.get('geometry_version',8)
    world=World(max_shots=24,lateral_noise_model=int(version>=8),split_step_mode=cfg.get('split_step_mode',0))
    profiles=profile_pairs(a.seed+1000,a.n);k1,k2=jax.random.split(jax.random.key(a.seed))
    states=sample_batch(jax.random.split(k1,a.n),profiles,world,.05,.65,1)
    keys=jax.random.split(k2,a.n)
    winner,reason,attempts,launches,mph,landing,stroke=map(np.asarray,screen(keys,states,profiles,params,world))
    resolved=winner>=0;receivers=1-np.asarray(states.hitter)
    rpos=np.asarray(states.positions)[np.arange(a.n),receivers];dist=np.linalg.norm(landing[:,:2]-rpos,axis=1)
    unreturned=resolved&(reason==int(Reason.DOUBLE_BOUNCE))&(attempts==1)&(launches==1)
    long=resolved&(launches>=5)
    medium=resolved&(launches>=4)&(launches<=7)
    returned=resolved&(launches>=2)
    centered=unreturned&(mph>=40)&(mph<=65)&(np.abs(rpos[:,1])<=1.3)&(np.abs(rpos[:,0])>=8.5)
    print('Pool',a.n,'mean attempts',float(attempts.mean()),'longest',int(attempts.max()),
          'five+ launches',int(long.sum()),'80+ returned candidates',int((returned&(mph>=80)).sum()),flush=True)
    specs=[
        ('Extended rally · longest selected',sorted(np.flatnonzero(long),key=lambda i:(-launches[i],i)),'long'),
        ('Medium rally · several exchanges',sorted(np.flatnonzero(medium),key=lambda i:(abs(launches[i]-5),i)),'medium'),
        ('Fast incoming shot · successful defense',sorted(np.flatnonzero(returned),key=lambda i:-mph[i]),'return'),
        ('Fast attack · unreturned',sorted(np.flatnonzero(unreturned),key=lambda i:-mph[i]),'attack'),
        ('Moderate shot · defensive diagnosis',sorted(np.flatnonzero(centered),key=lambda i:dist[i]),'center'),
    ]
    bank=network.bank_from(params,1);kinds=jnp.full(2,scripted.N_BASELINES,jnp.int32)
    cases=[];used=set();cache={}
    def get(i):
        if i not in cache:
            try:
                s=jax.tree.map(lambda x:x[i],states);pr=jax.tree.map(lambda x:x[i],profiles)
                cache[i]=record_point(keys[i],s,pr,kinds,bank,world,defense_diagnostics=True)
            except (ValueError,RuntimeError,AssertionError) as e:
                print('Rejected',i,str(e)[:180],flush=True);cache[i]=None
        return cache[i]
    for title,indices,mode in specs:
        found=None;fallback=None
        for idx in indices[:80]:
            if idx in used:continue
            c=get(idx)
            if c is None or c['winner']<0:continue
            n=sum(s['launched'] for s in c['shots'])
            if mode=='long' and n<5:continue
            if mode=='medium' and not 4<=n<=7:continue
            if mode=='return' and n<2:continue
            if mode in ('attack','center') and (len(c['shots'])!=1 or c['reason']!='DOUBLE_BOUNCE'):continue
            if mode=='center' and not c['shots'][0]['defense']['forecast_found']:
                if fallback is None:fallback=(idx,c)
                continue
            found=(idx,c);break
        if found is None:found=fallback
        if found is None:print('No verified',mode,flush=True);continue
        idx,c=found;used.add(idx)
        n=sum(s['launched'] for s in c['shots'])
        if mode in ('long','medium'):
            title=f'{n}-shot rally · '+('longest selected' if mode=='long' else 'medium-length exchange')
            note=f'Selected {n} launched shots from the screened pool, not a representative average. Follow the receiver split-step ring and movement after each hit.'
        elif mode=='return':
            title=f"{c['shots'][0]['launch_speed']*2.23694:.1f} mph incoming · returned"
            note='The first attack is intercepted and returned; watch the receiver’s split-step and preparation before the second strike.'
        else:
            title=f"{c['shots'][0]['launch_speed']*2.23694:.1f} mph · "+('unreturned attack' if mode=='attack' else 'defensive diagnosis')
            note=describe(c)
        c.update(title=title,seed=a.seed,selected_from=a.n,
            selection=f'Curated {mode}, candidate {idx+1}/{a.n}; pool mean {attempts.mean():.2f} attempts',
            profile_labels=['Synthetic player A','Synthetic player B'],
            policy_labels=[f"Racket V{version} · {meta['cumulative_points']:,} points"]*2,
            surface='hard',checkpoint_points=meta['cumulative_points'],noise_scale=1.,
            split_step_mode=int(world.split_step_mode),defense_note=note)
        cases.append(c);print('Saved',title,'attempts',len(c['shots']),'duration',round(c['duration'],2),
              'mph',[round((s['launch_speed'] or 0)*2.23694,1) for s in c['shots']],'reason',c['reason'],flush=True)
        a.json.parent.mkdir(parents=True,exist_ok=True);a.json.write_text(json.dumps(cases,indent=2,allow_nan=False)+'\n')
        write_viewer(a.out,cases)
    if len(cases)<3:raise RuntimeError('Fewer than three verified replays')
if __name__=='__main__':main()
