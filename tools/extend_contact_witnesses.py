"""Add separately revalidated loftier and faster witness templates at supported cells."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from tennisrl.players.profiles import sample_population
from tools.build_contact_witnesses import work

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    d=json.load(open(a.base));assert d['complete'];_,pop=sample_population(1051,44);pids=d['profile_ids'];cells={}
    for r in d['rows']:
        if r['passed']:cells[(r['profile'],*r['requested_contact'])]=r['requested_contact']
    jobs=[]
    for (i,*_),center in cells.items():
        b=pop[pids[i]].body
        for kind,v,n in [('cut',[7.,0.,-1.],[.88,0,.475]),('sweep',[7.,0.,4.],[.91,0,.415]),('sweep',[5.,0.,4.],[.80,0,.60])]:
            jobs.append((i,b,center,kind,v,n))
    print('extra jobs',len(jobs),flush=True);rows=list(d['rows'])
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futures=[ex.submit(work,j) for j in jobs]
        for ix,f in enumerate(as_completed(futures),1):
            rows.append(f.result())
            if ix%20==0 or ix==len(jobs):
                d.update(rows=rows,complete=ix==len(jobs),extension='Additional 7 m/s and lofted templates, same geometry and full sampled trajectory checks. No relaxed constraints.')
                tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(a.out);print(ix,'of',len(jobs),'additional passed',sum(r['passed'] for r in rows[len(rows)-ix:]),flush=True)
if __name__=='__main__':main()
