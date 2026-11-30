"""Build a conservative reference library for exact synthetic player profiles."""
import argparse,json,os,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from tennisrl.players.profiles import sample_population,default_profile
from tennisrl.players import contact_witness as cw
from tennisrl.players import articulated_chain as chain

def body_signature(b):
    return [float(b.height),float(b.mass),float(b.wingspan),float(b.shoulder_width),float(b.racket_reach),float(b.arm_asymmetry),float(b.jump_height)]
def work(args):
    i,b,center,kind,velocity,face=args
    start=time.perf_counter();f=cw.fit_witness(center,np.array(face,dtype=float),np.array(velocity,dtype=float),b,starts=10)
    if f['passed']:
        verification=cw.validate_path(f,b,-1,n=121,load_samples=21)
        passed=verification['passed'] and f['position_error_m']<=.012 and f['face_error_deg']<=3 and f['velocity_error_mps']<=.25
    else:verification=f.get('validation',{'reason':'kinematic_solver','passed':False});passed=False
    row=dict(profile=i,requested_contact=center,kind=kind,requested_velocity=velocity,requested_face=face,passed=bool(passed),reason=verification.get('reason') if not passed else 'ok',seconds=time.perf_counter()-start,
          position_error_m=f['position_error_m'],face_error_deg=f['face_error_deg'],velocity_error_mps=f['velocity_error_mps'])
    if passed:
        q=np.asarray(f['contact_q']);p=chain.pose(q,b,-1);n=p['face'];v=np.asarray(f['terminal_velocity_vector_mps'])
        row.update(head_center=p['head'].tolist(),ball_center=(p['head']+cw.BALL_RADIUS*n).tolist(),face=n.tolist(),velocity=v.tolist(),omega=verification['racket_omega'],window=verification['minimum_window_s'],clearance_m=verification['clearance_m'],load_ratio=verification['load_ratio'],ready_q=verification['ready_q'],contact_q=verification['contact_q'],contact_qdot=verification['contact_qdot'],nominal_follow_q=verification['nominal_follow_q'])
    return row

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--profiles',type=int,default=8);ap.add_argument('--workers',type=int,default=4);a=ap.parse_args()
    _,pop=sample_population(1051,44);order=np.argsort([p.body.height for p in pop]);ids=order[np.linspace(0,len(order)-1,a.profiles).round().astype(int)]
    profiles=[pop[i].body for i in ids];jobs=[]
    for i,b in enumerate(profiles):
        scale=b.height/1.83
        for x in (.65,.82):
            for y in (0.,-.25,-.45):
                for z in (.65,1.,1.35):
                    for kind,v,n in [('cut',[3.,0.,-1.],[.98,0,.2]),('sweep',[3.,0.,3.],[.995,0,.1])]:
                        jobs.append((i,b,[x*scale,y*scale,z*scale],kind,v,n))
    print('profiles',ids.tolist(),'jobs',len(jobs),flush=True)
    rows=[];a.out.parent.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        fs=[ex.submit(work,j) for j in jobs]
        for f in as_completed(fs):
            row=f.result();rows.append(row)
            if len(rows)%20==0 or len(rows)==len(jobs):
                print('progress',len(rows),'passed',sum(x['passed'] for x in rows),flush=True)
                temp=a.out.with_suffix('.tmp');temp.write_text(json.dumps(dict(profile_ids=ids.tolist(),signatures=[body_signature(b) for b in profiles],complete=len(rows)==len(jobs),scope='Provisional sampled collision and torque-proxy checked, exact single-arm synthetic profile; no human validation. Rejected unresolved candidates not evidence of anatomical impossibility.',rows=rows),indent=2)+'\n');temp.replace(a.out)
if __name__=='__main__':main()
