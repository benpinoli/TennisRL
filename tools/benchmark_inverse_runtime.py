"""Compare compiled sampled path check and rate kernel to offline certificates."""
import argparse,json,time
from pathlib import Path
import numpy as np
import jax,jax.numpy as jnp
from tennisrl.players import inverse_runtime as rt,inverse_impact as ii,articulated_chain as ac,contact_witness as cw
from tennisrl.players.profiles import sample_population

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('library','input','recheck','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();raw=json.load(open(a.library));d=json.load(open(a.input));audit=json.load(open(a.recheck));assert audit['complete'];lookup={r['index']:r for r in audit['rows']};_,pop=sample_population(1051,44)
    rows=[];seen=set()
    for r in d['rows']:
        if not r['solutions']:continue
        s=r['solutions'][0];b=pop[raw['profile_ids'][r['state']['profile']]].body;lo,hi,rates,trunk=ac.bounds(b);q=np.asarray(s['q']);dq=np.asarray(s['dq']);qr=np.asarray(s['ready_q']);after=np.asarray(s['dq_after']);via=np.asarray(s['via']);cap=s['capacity'];T=s['duration'];mode=s['mode'];torque=cw.limits(b)
        args=(qr,q,dq,after,T,cap,via,b,lo,hi,rates,trunk,torque);start=time.perf_counter()
        val=np.asarray(rt.verify_paths(*jax.tree.map(jnp.asarray,args),mode=mode,n=481,load_count=81));seconds=time.perf_counter()-start
        warm=mode in seen;seen.add(mode)
        # Use the actual contact Jacobian and its target for a bounded-rate
        # microbenchmark, not a second physical certificate.
        M,Mi,J,A,g=cw.mobility(q,b);bb=ii.linear_bounds(qr,q,T,mode,cap,b,via=via);residual=None;solve_seconds=None
        if bb is not None:
            l,u,_,_=bb
            if np.all(l<=u):
                t0=time.perf_counter();x,err=rt.bounded_rates(jnp.asarray(J),jnp.asarray(J@dq),jnp.asarray(np.zeros(12)),jnp.asarray(l),jnp.asarray(u),jnp.asarray(rates*cap));residual=float(err);solve_seconds=time.perf_counter()-t0
        rows.append(dict(index=r['index'],mode=mode,jax_pass=bool(val[0]),numpy_pass=lookup[r['index']]['passed'],warm=warm,seconds=seconds,pre_clear=float(val[1]),post_clear=float(val[2]),pre_load=float(val[3]),post_load=float(val[4]),rate_residual_mps=residual,rate_solve_seconds=solve_seconds))
        if len(rows)%10==0:print(len(rows),'of',len(audit['rows']),'parity',sum(x['jax_pass']==x['numpy_pass'] for x in rows),flush=True)
    out=dict(complete=True,scope='Compiled 481/81 path verification only; no online pose search, no end-to-end speed claim. Rate kernel uses geometric Jacobian at a known q and box bounds; physical path still must be verified.',rows=rows);a.out.write_text(json.dumps(out,indent=2)+'\n');print('parity',sum(x['jax_pass']==x['numpy_pass'] for x in rows),'/',len(rows),'warm median ms',1000*np.median([x['seconds'] for x in rows if x['warm']]),flush=True)
if __name__=='__main__':main()
