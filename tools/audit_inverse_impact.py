"""E32: state-conditioned inverse joint impact on captured first returns."""
import argparse,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from tennisrl.players import contact_map as cm,inverse_impact as ii
from tennisrl.players.profiles import sample_population

def work(job):
    index,state,pr,templates,m,poses,attempts,solutions=job
    start=time.monotonic();r=ii.solve_state(state,pr,templates,m,poses,attempts,solutions);return dict(index=index,seconds=time.monotonic()-start,**r)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('library','capture','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--n',type=int,default=0);p.add_argument('--seed',type=int,default=27109);p.add_argument('--workers',type=int,default=4);p.add_argument('--max-poses',type=int,default=7);p.add_argument('--max-attempts',type=int,default=180);p.add_argument('--max-solutions',type=int,default=1);a=p.parse_args()
    raw=json.load(open(a.library));cap=json.load(open(a.capture));assert cap['complete'];m=cm.load(a.library);_,pop=sample_population(1051,44)
    templates=[sorted([r for r in raw['rows'] if r['profile']==i and r['passed']],key=lambda r:(r['kind'],*r['requested_contact'])) for i in range(len(raw['profile_ids']))]
    states=[dict(s,surface=row['surface']) for row in cap['rows'] for s in row['mapped_contact_states']];ids=np.arange(len(states));np.random.default_rng(a.seed).shuffle(ids);ids=ids[:a.n] if a.n else ids
    jobs=[(int(i),states[i],pop[raw['profile_ids'][states[i]['profile']]],templates,m,a.max_poses,a.max_attempts,a.max_solutions) for i in ids];rows=[];start=time.monotonic()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futures=[ex.submit(work,j) for j in jobs]
        for n,f in enumerate(as_completed(futures),1):
            row=f.result();rows.append(row);print(n,'/',len(jobs),'state',row['index'],'success',bool(row['solutions']),'total',sum(bool(r['solutions']) for r in rows),'s',round(row['seconds'],1),'counts',row['counts'],flush=True)
            d=dict(complete=n==len(jobs),scope='Conditional inverse impulse + existing/adjusted pose, bounded direct/staged joint path, full passive forward and dense geometry/loads; exact captured state; no learning.',seed=a.seed,max_poses=a.max_poses,max_attempts=a.max_attempts,max_solutions=a.max_solutions,states=len(jobs),success=sum(bool(r['solutions']) for r in rows),rows=sorted(rows,key=lambda r:r['index']))
            tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(a.out)
if __name__=='__main__':main()
