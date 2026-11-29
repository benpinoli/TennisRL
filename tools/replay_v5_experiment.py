"""Inspect contrasting learned behaviors at the 200,064-point checkpoint."""
from pathlib import Path
import json
import numpy as np
import jax
import jax.numpy as jnp
from tennisrl.env.state import World,Reason,stack_profiles,sample_state
from tennisrl.env.rally import step
from tennisrl.players.profiles import sample_profile
from tennisrl.policies import grid
from tennisrl.evaluation.policies import choose
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.evaluation.replay import record_point
from tennisrl.physics import HARD,CLAY,GRASS
from tools.replay import policy_pair,write_viewer
from tools.evaluate_state_priors import neutral

model='runs/racket_v5_200k/checkpoint_01563.npz'

def trial(key,s,ps,kinds,bank,w):
    def cond(c):return ~c[1].done
    def body(c):
        key,state,last,launches,volleys=c;key,k1,k2=jax.random.split(key,3)
        choice=choose(k1,kinds[state.hitter],bank,state,ps,w,False);action=grid.decode(choice,state,ps);nxt,info=step(k2,state,action,ps,w)
        return key,nxt,jnp.where(info.launched,jnp.linalg.norm(info.launch[3:6])*2.23694,0.),launches+info.launched.astype(jnp.int32),volleys+(info.launched & (action.stroke==5) & (state.ball[2]>.85*ps.body.height[state.hitter])).astype(jnp.int32)
    _,f,last,n,v=jax.lax.while_loop(cond,body,(key,s,jnp.float32(0),jnp.int32(0),jnp.int32(0)))
    return f.winner,f.reason,f.shot_count,last,n,v

@jax.jit
def trials(keys,s,ps,kinds,bank,w):return jax.vmap(lambda k,s,p:trial(k,s,p,kinds,bank,w))(keys,s,ps)

settings=[('Neutral baseline · established rally',812,HARD,'hard','aggressive_baseliner','defensive_counterpuncher','long',512),('Fast attacking shot · explosive player',169,CLAY,'clay','explosive_shotmaker','all_court','fast',1024),('Compact high volley · net approach',1467,GRASS,'grass','serve_and_volley','flat_striker','volley',512)]
cases=[]
for title,seed,surface,sname,pa,pb,mode,n in settings:
    rng=np.random.default_rng(seed);profiles=stack_profiles(sample_profile(rng,pa),sample_profile(rng,pb));world=World(surface=surface,noise_scale=1.,max_shots=24)
    keys=jax.random.split(jax.random.key(seed),4);example=sample_state(keys[0],profiles,world,.03,.35)
    kinds,bank,_=policy_pair(model,model,example,profiles,world);pairs=jax.tree.map(lambda x:jnp.repeat(x[None],n,axis=0),profiles)
    states=sample_batch(jax.random.split(keys[0],n),pairs,world,.03,.35,0 if mode=='long' else 2)
    if mode=='long':states=jax.vmap(neutral)(jax.random.split(keys[2],n),states,pairs)
    rollkeys=jax.random.split(keys[1],n)
    winner,reason,shots,last,launches,volleys=map(np.asarray,trials(rollkeys,states,pairs,kinds,bank,world))
    eligible=np.flatnonzero(winner>=0)
    if mode=='long':indices=sorted(eligible,key=lambda x:-shots[x]);criterion=f'Longest resolved neutral point from {n} candidates; typical mean {shots.mean():.2f}'
    elif mode=='fast':
        eligible=np.flatnonzero((winner>=0)&(reason==int(Reason.DOUBLE_BOUNCE))&(last>=85.))
        indices=sorted(eligible,key=lambda x:(-min(shots[x],5),-last[x]));criterion=f'Selected unreturned ≥85 mph launch from {n} learned candidates; {len(eligible)} qualified'
        if not len(indices):
            eligible=np.flatnonzero((winner>=0)&(reason==int(Reason.DOUBLE_BOUNCE)));indices=sorted(eligible,key=lambda x:-last[x]);criterion=f'Fastest unreturned launch from {n} learned candidates; no ≥85 mph case'
    else:
        eligible=np.flatnonzero((winner>=0)&(volleys>0));indices=sorted(eligible,key=lambda x:-shots[x]);criterion=f'Selected high compact volley from {n} independent states; {len(eligible)} points qualified, mean {shots.mean():.2f}'
        if not len(indices):
            indices=sorted(np.flatnonzero(winner>=0),key=lambda x:-shots[x]);criterion=f'Longest stress-state point from {n}; no high volley qualified'
    print(title,'candidates',n,'mean',shots.mean(),'longest',max(shots),'fast qualifying',int(((reason==int(Reason.DOUBLE_BOUNCE))&(last>=85)).sum()),flush=True)
    found=None
    for idx in indices:
        st=jax.tree.map(lambda x:x[idx],states)
        try: c=record_point(rollkeys[idx],st,profiles,kinds,bank,world)
        except (AssertionError,RuntimeError,ValueError) as e:print('skip',idx,str(e)[:160],flush=True);continue
        if c['winner']<0:continue
        if mode=='fast' and (not c['shots'][-1]['launched'] or c['reason']!='DOUBLE_BOUNCE'):continue
        if mode=='fast' and '≥85 mph launch' in criterion and c['shots'][-1]['launch_speed']*2.23694<85.:continue
        if mode=='volley' and len(eligible) and not any(r['stroke']=='Volley' and r['launched'] for r in c['shots']):continue
        found=c;break
    if found is None:raise RuntimeError(f'No verified replay for {title}')
    found.update(title=title,seed=seed,policy_labels=['Racket-v5 · 200,064 points']*2,profile_labels=[pa.replace('_',' ').title(),pb.replace('_',' ').title()],selected_from=n,selection=criterion,surface=sname,noise_scale=1.,checkpoint_points=200064)
    cases.append(found);print('Saved',title,'attempts',len(found['shots']),'final mph',round((found['shots'][-1]['launch_speed'] or 0)*2.23694,1),'duration',round(found['duration'],2),found['reason'],flush=True)
    Path('runs/racket_v5_200k/replays.json').write_text(json.dumps(cases,indent=2)+'\n');write_viewer('/workspace/shared/downloads/TennisRL-Racket-v5-200064.html',cases)
assert len(cases)==3
