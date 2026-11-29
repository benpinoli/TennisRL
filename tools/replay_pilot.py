"""Select three verified full-noise v6 pilot examples from one frozen batch."""
import argparse,json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from tennisrl.env.state import World,observe,validate_state
from tennisrl.env.rally import step
from tennisrl.policies import grid,network,scripted
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.evaluation.replay import record_point
from tennisrl.training.checkpoint import load_policy
from tools.benchmark_rally import profile_pairs
from tools.replay import write_viewer

@jax.jit
def trials(keys,states,profiles,params,world):
    def one(k,s,p):
        def cond(c):return ~c[1].done
        def body(c):
            k,s,d,v,n=c;k,k1,k2=jax.random.split(k,3);logits,_=network.forward(params,observe(s,p,s.hitter,world=world));a=grid.decode(grid.sample_logits(k1,logits,False,params.action_w)[0],s,p);ns,info=step(k2,s,a,p,world);mph=jnp.linalg.norm(info.launch[3:6])*2.23694;d=jnp.maximum(d,jnp.where(info.launched&((a.stroke==0)|(a.stroke==1)),mph,0.));v=jnp.maximum(v,jnp.where(info.launched&(a.stroke==5),mph,0.));return k,ns,d,v,n+info.launched.astype(jnp.int32)
        _,f,d,v,n=jax.lax.while_loop(cond,body,(k,s,jnp.float32(0),jnp.float32(0),jnp.int32(0)));return f.winner,f.shot_count,d,v,n
    return jax.vmap(one)(keys,states,profiles)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--json',required=True,type=Path);p.add_argument('--n',type=int,default=384);p.add_argument('--seed',type=int,default=36127);a=p.parse_args();params,meta=load_policy(a.model);world=World(max_shots=24);ps=profile_pairs(a.seed+1000,a.n);k1,k2=jax.random.split(jax.random.key(a.seed));ss=sample_batch(jax.random.split(k1,a.n),ps,world,.05,.4,1);keys=jax.random.split(k2,a.n);winner,shots,drive,volley,launches=map(np.asarray,trials(keys,ss,ps,params,world));print('sample',a.n,'mean attempts',shots.mean(),'max',shots.max(),'fastest drive',drive.max(),flush=True)
    bank=network.bank_from(params,1);kinds=jnp.full(2,scripted.N_BASELINES,jnp.int32);eligible=np.flatnonzero((winner>=0)&(launches>=3));specs=[('Longest resolved point','long',sorted(eligible,key=lambda i:-launches[i])),('Multi-shot point with fastest drive','drive',sorted(eligible,key=lambda i:-drive[i])),('Multi-shot point with compact volley','volley',sorted(eligible,key=lambda i:-volley[i]))];used=set();cases=[]
    for title,mode,indices in specs:
      for idx in indices:
        if idx in used:continue
        if mode=='drive' and drive[idx]<=0:continue
        if mode=='volley' and volley[idx]<=0:continue
        s=jax.tree.map(lambda v:v[idx],ss);pr=jax.tree.map(lambda v:v[idx],ps)
        try:c=record_point(keys[idx],s,pr,kinds,bank,world)
        except (AssertionError,RuntimeError,ValueError) as e:print('skip',idx,str(e)[:110],flush=True);continue
        if c['winner']<0 or sum(r['launched'] for r in c['shots'])<3:continue
        if mode=='drive' and not any(r['stroke'] in ('Forehand','Backhand') and r['launched'] for r in c['shots']):continue
        if mode=='volley' and not any(r['stroke']=='Volley' and r['launched'] for r in c['shots']):continue
        c.update(title=title,seed=a.seed,policy_labels=[f"Racket-v6 pilot · {meta['cumulative_points']:,} points"]*2,profile_labels=['Synthetic player A','Synthetic player B'],selected_from=a.n,selection=f'Curated {mode} example from {a.n} seeded full-noise points; sample mean {shots.mean():.2f} attempts',surface='hard',checkpoint_points=meta['cumulative_points']);cases.append(c);used.add(idx);print('saved',title,len(c['shots']),flush=True);break
      else:print('No verified matching example:',title,flush=True)
    if not cases:raise RuntimeError('No replay verified')
    a.json.write_text(json.dumps(cases,indent=2)+'\n');write_viewer(a.out,cases)
if __name__=='__main__':main()
