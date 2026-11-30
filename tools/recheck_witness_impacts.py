"""Dense independent inverse-dynamics checks of successful legal target shots."""
import argparse,json
from pathlib import Path
import numpy as np
from tennisrl.players import contact_map as cm,contact_witness as cw,joint_impact as ji,articulated_chain as ac
from tennisrl.players.profiles import sample_population
from tennisrl.env.state import World

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--library',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    raw=json.load(open(a.library));d=json.load(open(a.audit));assert d['complete'];m=cm.load(a.library);_,pop=sample_population(1051,44);ball=World().ball
    results=[];cache={}
    for r in d['rows']:
        if not r.get('legal_landing'):continue
        i=r['profile'];pr=pop[raw['profile_ids'][i]];b=pr.body;h=pr.handedness
        reflect=np.array([1.,h,1.]);axial=np.array([h,1.,h]);incoming=np.array([-r['incoming_mps'],0.,-.6]);spin=np.array([0.,100.,0.])
        centers,faces,_,_,_,_,valid,fam=cm.profile(m,b,h)
        bounce=int(r['family']!=5);matches,kinds=cm.match(m,np.asarray(r['contact']),b,h,bounce)
        vo=np.asarray(r['launch'][3:6]);wo=np.asarray(r['launch'][6:9]);candidates=[]
        for k in np.flatnonzero(matches&(kinds==r['family'])&valid):
            n=faces[k]*reflect;delta=(np.asarray(r['contact'])-centers[k])*reflect;tan=delta-(delta@n)*n;Jc=m.J[i,k]+np.cross(m.Jomega[i,k].T,tan).T
            q=m.q[i,k].astype(float);dq=m.dq[i,k].astype(float);M=m.M[i,k].astype(float);Mi=m.Minv[i,k].astype(float)
            arm=-ball.radius*n;I=ball.mass*ball.radius**2*ball.inertia_ratio
            u=Jc@dq-incoming*reflect-np.cross(spin*axial,arm);W=Jc@Mi@Jc.T+np.eye(3)/ball.mass+(ball.radius**2/I)*(np.eye(3)-np.outer(n,n))
            j,ok=ji.impulse_solve(u,n,W,b.racket_restitution,b.racket_friction,np)
            v=(incoming*reflect+j/ball.mass)*reflect;w=(spin*axial+np.cross(arm,j)/I)*axial
            err=np.linalg.norm(v-vo)+.01*np.linalg.norm(w-wo)
            if ok:candidates.append((err,k,q,dq-Mi@Jc.T@j))
        if not candidates:results.append(dict(row=r,reproduced=False));continue
        err,k,q,dq=min(candidates,key=lambda x:x[0]);key=(i,k,tuple(r['contact']),r['incoming_mps'])
        if key not in cache:
            u=np.linspace(0.,1.,241);qs=q+(u-.5*u*u)[:,None]*cw.FOLLOW_S*dq
            lo,hi,rates,trunk=ac.bounds(b)
            clear=min(cw.clearance(x,b,-1) for x in qs)
            ix=np.linspace(0,240,41).round().astype(int);load=max(np.max(abs(cw.generalized_load(qs[j],(1-u[j])*dq,-dq/cw.FOLLOW_S,b,-1))/cw.limits(b)) for j in ix)
            passed=clear>=.004 and load<=1 and np.all(qs>=lo-1e-6) and np.all(qs<=hi+1e-6) and np.all(abs(dq)<=rates+1e-5) and abs(dq[0]+dq[1])<=trunk+1e-5 and np.all(abs(dq/cw.FOLLOW_S)<=rates*cw.ACCEL_RATIO)
            cache[key]=dict(dense_clearance_m=float(clear),dense_load_ratio=float(load),dense_pass=bool(passed))
        results.append(dict(profile=i,template=int(k),contact=r['contact'],depth_m=r['depth_m'],incoming_mps=r['incoming_mps'],family=r['family'],reproduced=bool(err<.01),launch_error=float(err),**cache[key]))
    out=dict(complete=True,legal_launches=len(results),reproduced=sum(r['reproduced'] for r in results),dense_pass=sum(r.get('dense_pass',False) and r['reproduced'] for r in results),rows=results)
    a.out.write_text(json.dumps(out,indent=2)+'\n');print({k:v for k,v in out.items() if k!='rows'},flush=True)
if __name__=='__main__':main()
