"""Matched timing-only intervention: identical V15 terminal poses and velocities."""
import argparse,collections,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from tennisrl.players import joint_preparation as jp,contact_witness as cw
from tennisrl.players.profiles import sample_population

def work(job):
    row,b=job;qr,q,dq=map(np.asarray,(row['ready_q'],row['contact_q'],row['contact_qdot']))
    # Search increasing time, no assumption of monotonic feasibility. Keep
    # fastest trajectory for each of four fatigue load-capacity bins.
    bins=[1.,.9,.8,.7];best=[None]*len(bins);reasons=collections.Counter()
    follow=jp.nominal_follow(q,dq,b)
    for T in np.arange(.12,.58,.02):
        T=round(float(T),4)
        if all(x is not None for x in best):break
        for mode in ('direct','staged'):
            if mode=='staged' and T<=cw.SWING_S+.039:continue
            v,why=jp.validate(qr,q,dq,T,mode,b,n=41,load_samples=9);reasons[why]+=1
            if v is None:continue
            # Dense independent pass, check same terminal state.
            v,why=jp.validate(qr,q,dq,T,mode,b,n=241,load_samples=41);reasons['dense_'+why]+=1
            if v is None:continue
            v['load_ratio']=max(v['load_ratio'],float(follow))
            if v['load_ratio']>1:continue
            for i,cap in enumerate(bins):
                if v['load_ratio']<=cap and (best[i] is None or (v['window'],v['load_ratio'])<(best[i]['window'],best[i]['load_ratio'])):best[i]=v
    paths=[]
    for x in best:
        if x is not None and x not in paths:paths.append(x)
    # Preserve V15 path exactly as fallback; no deletion or changed contact.
    out=dict(row,prep_alternatives=paths,prep_search=dict(candidate_reasons=dict(reasons),bins=bins))
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    d=json.load(open(a.input));assert d['complete'];_,pop=sample_population(1051,44)
    accepted=[r for r in d['rows'] if r['passed']];jobs=[(r,pop[d['profile_ids'][r['profile']]].body) for r in accepted]
    rows=[];start=time.monotonic()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futures=[ex.submit(work,j) for j in jobs]
        for i,f in enumerate(as_completed(futures),1):
            rows.append(f.result())
            if i%10==0 or i==len(jobs):
                print(i,'/',len(jobs),'shortened',sum(bool(r['prep_alternatives']) for r in rows),'seconds',round(time.monotonic()-start),flush=True)
                out=dict(d,rows=sorted(rows,key=lambda r:(r['profile'],r['kind'],r['requested_contact'],r['requested_velocity'],r['requested_face'])),complete=i==len(jobs),scope='Timing-only: same V15 contact pose, face, velocity, neutral ready pose and nominal follow-through; bounded direct/staged search; original timing retained.')
                tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(out,indent=2)+'\n');tmp.replace(a.out)
if __name__=='__main__':main()
