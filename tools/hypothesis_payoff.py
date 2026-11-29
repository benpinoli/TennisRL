"""E8: matched first shot, native spin, fixed aim/effort, frozen continuation."""
import argparse,json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from tennisrl.env.state import World,Reason
from tennisrl.env.action import Action
from tennisrl.env.rally import step
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.evaluation.policies import point
from tennisrl.policies import network,scripted
from tennisrl.training.checkpoint import load_policy
from tools.hypothesis_probe import control_batch,ready_flags
from tools.benchmark_rally import profile_pairs

@jax.jit
def payoff(keys,states,ps,params,world,kind,pace,spin):
    bank=network.bank_from(params,1);kinds=jnp.full(2,scripted.N_BASELINES,jnp.int32);action=Action(jnp.array([10.4,1.7]),pace,jnp.array([0.,spin,0.]),kind,jnp.array([-10.5,0.]))
    def one(k,s,p):
        k,k1=jax.random.split(k);ns,info=step(k1,s,action,p,world);f=point(k,ns,p,kinds,bank,world).state;hit=info.launched;legal=hit&((ns.reason!=int(Reason.OUT))&((ns.reason!=int(Reason.NET))| (ns.winner==s.hitter)))
        return jnp.array([f.winner==s.hitter,f.winner>=0,hit,legal,info.contact,jnp.linalg.norm(info.launch[3:6])*2.23694,info.racket_feasible,ready_flags(s,p)[0],ready_flags(s,p)[1]])
    return jax.vmap(one)(keys,states,ps)

def summarize(x):
    hit=x[:,2]>0;legal=x[:,3]>0;return {'n':len(x),'resolved':int(x[:,1].sum()),'wins':int(x[:,0].sum()),'launches':int(hit.sum()),'legal':int(legal.sum()),'returns':int(x[:,4].sum()),'mean_legal_mph':float(x[legal,5].mean()) if legal.any() else None,'drive_ready':int(x[:,7].sum()),'slice_ready':int(x[:,8].sum())}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--n',type=int,default=128);p.add_argument('--seed',type=int,default=36129);a=p.parse_args();params,meta=load_policy(a.model);world=World(max_shots=24);k1,k2=jax.random.split(jax.random.key(a.seed));ps=profile_pairs(a.seed+1000,a.n);states=sample_batch(jax.random.split(k1,a.n),ps,world,.0,.15,1);keys=jax.random.split(k2,a.n);rows=[]
    for prep in (.25,.65):
      ss=control_batch(states,ps,.62,prep,0)
      for pace in (.74,.95):
        x=np.asarray(payoff(keys,ss,ps,params,world,jnp.int32(0),jnp.float32(pace),jnp.float32(.4)));y=np.asarray(payoff(keys,ss,ps,params,world,jnp.int32(2),jnp.float32(pace),jnp.float32(-.75)));eligible=(x[:,1]>0)&(y[:,1]>0);d=x[eligible,0]-y[eligible,0];se=d.std(ddof=1)/np.sqrt(len(d));row={'prep':prep,'pace':pace,'drive':summarize(x),'slice':summarize(y),'paired_n':int(eligible.sum()),'paired_win_diff':float(d.mean()),'ci95':[float(d.mean()-1.96*se),float(d.mean()+1.96*se)]};rows.append(row);print(row,flush=True);a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps({'seed':a.seed,'checkpoint_points':meta['cumulative_points'],'scope':'Paired neutral synthetic FH contact, fixed target and recovery, native spin; frozen v6 pilot continuation, full noise.','rows':rows},indent=2)+'\n')
if __name__=='__main__':main()
