"""E5: paired receiver-intercept intervention; no policy or launch changes."""
import argparse,json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from tennisrl.env.state import World,observe
from tennisrl.env.rally import batch_step
from tennisrl.evaluation.rollout import sample_batch
from tennisrl.training.checkpoint import load_policy
from tennisrl.policies import grid,network
from tools.benchmark_rally import profile_pairs
from tools.hypothesis_probe import ready_flags


def stats(x,y):
    d=y.astype(float)-x.astype(float);se=d.std(ddof=1)/np.sqrt(len(d));return {'original':float(x.mean()),'flexibility':float(y.mean()),'difference':float(d.mean()),'ci95':[float(d.mean()-1.96*se),float(d.mean()+1.96*se)]}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--n',type=int,default=512);p.add_argument('--seed',type=int,default=36119);a=p.parse_args()
    params,_=load_policy(a.model);world=World(max_shots=24,noise_scale=1.,intercept_mode=1);ps=profile_pairs(a.seed+1000,a.n);k1,k2,k3=jax.random.split(jax.random.key(a.seed),3);states=sample_batch(jax.random.split(k1,a.n),ps,world,.05,.65,1);keys=jax.random.split(k3,a.n)
    logits,_=network.forward(params,jax.vmap(lambda s,p:observe(s,p,s.hitter,world=world))(states,ps));choices=jax.vmap(lambda k,l:grid.sample_logits(k,l,False,params.action_w)[0])(jax.random.split(k2,a.n),logits);actions=jax.vmap(grid.decode)(choices,states,ps)
    rows=[]
    for mode in (1,2):
        ns,info=batch_step(keys,states,actions,ps,world._replace(intercept_mode=mode));flags=jax.jit(jax.vmap(ready_flags))(ns,ps)
        row=jax.device_get((info.launched,info.contact,flags,info.launch));rows.append(row);print('mode',mode,'launches',int(row[0].sum()),'returns',int(row[1].sum()),'drive_ready_returns',int((row[1]&row[2][:,0]).sum()),flush=True)
    x,y=rows;np.testing.assert_array_equal(x[0],y[0]);np.testing.assert_allclose(x[3],y[3],rtol=1e-6,atol=1e-6);eligible=x[0];x=tuple(v[eligible] for v in x);y=tuple(v[eligible] for v in y)
    result={'seed':a.seed,'n':a.n,'launched':int(eligible.sum()),'scope':'Identical frozen v5 intentions, v6 height geometry, launch and noise; only intercept scoring intervention.', 'return':stats(x[1],y[1]),'drive_ready_return':stats(x[1]&x[2][:,0],y[1]&y[2][:,0]),'both_ready_return':stats(x[1]&x[2][:,0]&x[2][:,1],y[1]&y[2][:,0]&y[2][:,1]),'slice_ready_return':stats(x[1]&x[2][:,1],y[1]&y[2][:,1])}
    result['passes_gate']=result['drive_ready_return']['difference']>=.05 and result['return']['difference']>=-.05
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
if __name__=='__main__':main()
