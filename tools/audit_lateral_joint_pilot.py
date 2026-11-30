"""Third path check and independent physical impact for E29 offline templates."""
import argparse,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from tennisrl.players import articulated_chain as ac,contact_witness as cw,joint_preparation as jp,joint_impact as ji,strike_zone,racket
from tennisrl.players.profiles import sample_population
from tennisrl.env.state import World
from tennisrl.physics import flight,Event
from tennisrl.physics.core import in_bounds
from tools.build_lateral_joint_pilot import follow

def work(args):
    r,pr,qr=args;b=pr.body
    if not r['passed']:return r,[]
    q,dq=map(np.asarray,(r['contact_q'],r['contact_qdot']));qr=np.asarray(qr);assert np.allclose(qr,r['ready_q'])
    path,why=jp.validate(qr,q,dq,r['window'],'direct',b,481,81);fo=follow(q,dq,b,481,81)
    if path is None or fo is None:return dict(r,passed=False,reason='third_'+(why if path is None else 'followthrough')),[]
    r=dict(r,third_check=True,load_ratio=max(path['load_ratio'],fo['load_ratio']),clearance_m=min(path['clearance_m'],fo['clearance_m']))
    assert np.linalg.norm(ac.pose(qr,b,-1)['head']-racket.ready_pose(b,np))<=.02+1e-6
    M,Mi,J,A,g=cw.mobility(q,b);assert np.linalg.eigvalsh(M).min()>0
    W=World();ball=W.ball;n=np.asarray(r['face']);vr=J@dq;arm=-ball.radius*n;mass=ball.mass;I=mass*ball.radius**2*ball.inertia_ratio
    C=J@Mi@J.T+np.eye(3)/mass+(ball.radius**2/I)*(np.eye(3)-np.outer(n,n));h=pr.handedness;reflect=np.array([1,h,1]);axial=np.array([h,1,h]);center=np.asarray(r['ball_center'])*reflect
    rows=[]
    for speed in (6.,12.,20.):
        vin=np.array([-speed,0.,-.6]);omega=np.array([0.,100.,0.]);u=vr-(vin+np.cross(omega,arm))
        j,ok=ji.impulse_solve(u,n,C,b.racket_restitution,b.racket_friction,np);vo=vin+j/mass;wo=omega+np.cross(arm,j)/I;after=dq-Mi@J.T@j
        E0=.5*mass*vin@vin+.5*I*omega@omega+.5*dq@M@dq;E1=.5*mass*vo@vo+.5*I*wo@wo+.5*after@M@after
        post=follow(q,after,b,241,41) if ok and E1<=E0+1e-6 and vo[0]>0 else None
        for kind in ((2,5) if r['label']=='block' else (0,)):
            cap=b.racket_max_speed*pr.strokes.racket_speed_fraction[kind]
            allowed=post is not None and np.linalg.norm(vr)<=cap+1e-6 and strike_zone.height_eligible(center[2],b,kind,np)
            for depth in (2.5,8.,10.5):
                pos=np.array([-depth,0.]);old,_=strike_zone.matching_options(pos,np.r_[pos,0.]+center,b,np.zeros(4),h,0,int(kind!=5),np,pr.fatigue)
                row=dict(profile=r['profile'],label=r['label'],contact=center.tolist(),kind=kind,incoming_mps=speed,depth_m=depth,legacy_union_accepts=bool(old.any()),launched=bool(allowed),outgoing_mph=float(np.linalg.norm(vo)*2.23694),racket_speed_mps=float(np.linalg.norm(vr)),racket_cap_mps=float(cap))
                if allowed:
                    launch=np.r_[np.r_[pos,0.]+center,vo*reflect,wo*axial];f=flight(launch,W.ball,W.air,W.court)
                    row.update(legal_landing=bool(f.event==Event.GROUND and in_bounds(f.state[:3],1,W.court,np)),launch=launch.tolist(),post_clearance_m=post['clearance_m'],post_load_ratio=post['load_ratio'],energy_delta_j=float(E1-E0))
                rows.append(row)
    return r,rows

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--library-out',type=Path,required=True);a=p.parse_args();d=json.load(open(a.input));assert d['complete'];_,pop=sample_population(1051,44)
    jobs=[(r,pop[d['profile_ids'][r['profile']]],d['canonical_ready_q'][r['profile']]) for r in d['rows']];rows=[];templates=[]
    with ProcessPoolExecutor(max_workers=4) as ex:
        futures=[ex.submit(work,j) for j in jobs]
        for i,f in enumerate(as_completed(futures),1):
            r,imp=f.result();templates.append(r);rows.extend(imp)
            if i%20==0 or i==len(jobs):print(i,'/',len(jobs),'accepted',sum(x['passed'] for x in templates),'legal',sum(x.get('legal_landing',False) for x in rows),flush=True)
    d['rows']=sorted(templates,key=lambda r:(r['profile'],r['label'],r['requested_contact']));d['joint_timing_difficulty']=True;d['scope']+=' Third checked 481/81; offline only.'
    a.library_out.write_text(json.dumps(d,indent=2)+'\n');a.out.write_text(json.dumps(dict(complete=True,scope='Offline exact-center actual passive impulse from lateral pilot; no policy, same fixed eye-level posture per profile, stationary neutral fatigue; old contact union recorded but engine not changed.',rows=rows),indent=2)+'\n')
if __name__=='__main__':main()
