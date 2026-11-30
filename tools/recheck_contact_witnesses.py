"""Independent dense path recheck of every previously accepted template."""
import argparse,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from tennisrl.players import contact_witness as cw,articulated_chain as chain
from tennisrl.players.profiles import sample_population

def check(job):
    r,b=job
    if not r['passed']:return r
    q=np.asarray(r['contact_q']);dq=np.asarray(r['contact_qdot'])
    fit=dict(path=dict(q=[q-.5*cw.SWING_S*dq]),contact_q=q,contact_qdot=dq)
    v=cw.validate_path(fit,b,-1,n=241,load_samples=41)
    p=chain.pose(q,b,-1);M,Mi,J,A,g=cw.mobility(q,b)
    face=np.asarray(r['requested_face']);face/=np.linalg.norm(face)
    errors=(np.linalg.norm(p['head']+cw.BALL_RADIUS*p['face']-r['requested_contact']),np.degrees(np.arccos(np.clip(p['face']@face,-1,1))),np.linalg.norm(J@dq-r['requested_velocity']))
    valid=v['passed'] and errors[0]<=.018 and errors[1]<=3 and errors[2]<=.25 and np.linalg.eigvalsh(M).min()>0 and np.max(abs(M@Mi-np.eye(12)))<1e-8
    r=dict(r,dense_recheck=dict(passed=bool(valid),errors=list(map(float,errors)),minimum_inertia_eigenvalue=float(np.linalg.eigvalsh(M).min())))
    if not valid:r.update(passed=False,reason='dense_recheck_'+v['reason'])
    else:r.update(clearance_m=v['clearance_m'],load_ratio=v['load_ratio'],ready_q=v['ready_q'],omega=v['racket_omega'])
    return r

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    d=json.load(open(a.input));assert d['complete'];_,pop=sample_population(1051,44)
    jobs=[(r,pop[d['profile_ids'][r['profile']]].body) for r in d['rows']]
    before=sum(r['passed'] for r in d['rows'])
    with ProcessPoolExecutor(max_workers=4) as ex:rows=list(ex.map(check,jobs))
    rows.sort(key=lambda r:(r['profile'],r['kind'],r['requested_contact'],r['requested_velocity'],r['requested_face']))
    d.update(rows=rows,dense_recheck=dict(before=before,after=sum(r['passed'] for r in rows),path_samples_each_phase=241,load_samples_each_phase=41))
    a.out.write_text(json.dumps(d,indent=2)+'\n');print(d['dense_recheck'],flush=True)
if __name__=='__main__':main()
