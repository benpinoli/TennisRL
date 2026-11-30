"""Third path check and fatigue retiming load certificates."""
import argparse,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from tennisrl.players import joint_preparation as jp,contact_witness as cw
from tennisrl.players.profiles import sample_population

def verify(job):
    r,b=job;qr,q,dq=map(np.asarray,(r['ready_q'],r['contact_q'],r['contact_qdot']));accepted=[];rejected=[]
    for path in r['prep_alternatives']:
        T=path['window'];mode=path['mode']
        v,why=jp.validate(qr,q,dq,T,mode,b,n=481,load_samples=81)
        if v is None:rejected.append(dict(path=path,reason=why));continue
        # For retiming q(t*c), qdot and qdd scale by c and c^2.
        # tau(c)=c^2*(tau(1)-g)+g. |tau(c)|/c has its maximum
        # over a positive interval at an endpoint (same-sign convex or
        # opposite-sign monotonic signed ratio). Evaluate both endpoints.
        func=jp.direct_path if mode=='direct' else jp.staged_path
        Q,V,D=func(qr,q,dq,T,81)
        u=np.linspace(0,1,81)[:,None];Q=np.concatenate((Q,q+(u-.5*u*u)*cw.FOLLOW_S*dq));V=np.concatenate((V,(1-u)*dq));D=np.concatenate((D,np.broadcast_to(-dq/cw.FOLLOW_S,(81,len(q)))))
        full=np.array([cw.generalized_load(x,y,z,b,-1) for x,y,z in zip(Q,V,D)])
        grav=np.array([cw.generalized_load(x,np.zeros(12),np.zeros(12),b,-1) for x in Q])
        lim=cw.limits(b);ratio=lambda c:np.max(abs(c*c*(full-grav)+grav)/(c*lim))
        if ratio(1)>1:rejected.append(dict(path=path,reason='full_load'));continue
        floor=next(float(c) for c in np.linspace(.6,1.,41) if ratio(c)<=1)
        # Explicit finite difference recomputation verifies endpoint scaling.
        recalculated=max(np.max(abs(cw.generalized_load(x,floor*y,floor*floor*z,b,-1))/(floor*lim)) for x,y,z in zip(Q,V,D))
        if recalculated>1+1e-6:rejected.append(dict(path=path,reason='retimed_load'));continue
        v.update(capacity_floor=floor,load_ratio=float(ratio(1)),retimed_load_ratio=float(recalculated));accepted.append(v)
    # A path dominated in both time and certified capacity adds no option.
    accepted=[p for p in accepted if not any((q['window']<=p['window'] and q['capacity_floor']<=p['capacity_floor']) and (q['window']<p['window'] or q['capacity_floor']<p['capacity_floor']) for q in accepted)]
    return dict(r,prep_alternatives=accepted,prep_recheck_rejected=rejected)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    d=json.load(open(a.input));assert d['complete'];_,pop=sample_population(1051,44)
    jobs=[(r,pop[d['profile_ids'][r['profile']]].body) for r in d['rows']]
    with ProcessPoolExecutor(max_workers=4) as ex:rows=list(ex.map(verify,jobs))
    d['rows']=rows;d['third_check']=dict(samples_per_phase=481,load_samples_per_phase=81,accepted=sum(len(r['prep_alternatives']) for r in rows),rejected=sum(len(r['prep_recheck_rejected']) for r in rows))
    a.out.write_text(json.dumps(d,indent=2)+'\n');print(d['third_check'],flush=True)
if __name__=='__main__':main()
