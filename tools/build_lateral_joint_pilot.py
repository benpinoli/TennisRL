"""E29: exploratory ordinary/central compact contact coverage from one ready q per body."""
import argparse,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from tennisrl.players import articulated_chain as ac,contact_witness as cw,joint_preparation as jp,racket
from tennisrl.players.profiles import sample_population

def follow(q,dq,b,n=41,load_samples=9):
    lo,hi,rates,trunk=ac.bounds(b);u=np.linspace(0,1,n)[:,None];Q=q+(u-.5*u*u)*cw.FOLLOW_S*dq
    if np.any(Q<lo-1e-7) or np.any(Q>hi+1e-7) or np.any(abs(dq)>rates+1e-7) or abs(dq[0]+dq[1])>trunk+1e-7 or np.any(abs(dq/cw.FOLLOW_S)>rates*cw.ACCEL_RATIO+1e-7):return None
    clear=min(cw.clearance(x,b,-1) for x in Q)
    if clear<.004:return None
    v=(1-u)*dq;ix=np.linspace(0,n-1,load_samples).round().astype(int);load=max(np.max(abs(cw.generalized_load(Q[i],v[i],-dq/cw.FOLLOW_S,b,-1))/cw.limits(b)) for i in ix)
    if load>1:return None
    return dict(clearance_m=float(clear),load_ratio=float(load),end=Q[-1].tolist())

def work(args):
    i,b,qr,center,label,velocity,face=args;kind='cut' if label=='block' else 'sweep';start=time.monotonic()
    normal=np.asarray(face,dtype=float);normal/=np.linalg.norm(normal);head=np.asarray(center)-cw.BALL_RADIUS*normal
    def verify(f):
        if f['position_error_m']>.012 or f['face_error_deg']>3 or f['velocity_error_mps']>.25:return dict(passed=False,reason='terminal_residual')
        q,dq=map(np.asarray,(f['contact_q'],f['contact_qdot']))
        fo=follow(q,dq,b)
        if fo is None:return dict(passed=False,reason='followthrough')
        for T in np.arange(.18,.85,.06):
            T=round(float(T),4);p,why=jp.validate(qr,q,dq,T,'direct',b,41,9)
            if p is None:continue
            p,why=jp.validate(qr,q,dq,T,'direct',b,241,41)
            if p is None:continue
            fo=follow(q,dq,b,241,41)
            if fo is None:return dict(passed=False,reason='dense_followthrough')
            return dict(passed=True,reason='ok',path=p,follow=fo)
        return dict(passed=False,reason='preparation_path')
    f=ac.fit_contact(head,normal,np.asarray(velocity),b,-1,racket.ready_pose(b,np),np.zeros(4),.85,duration=.14,starts=8,segment_bounds=True,validator=verify,use_legacy_time=False)
    v=f.get('validation',dict(passed=False,reason='terminal_solver'))
    row=dict(profile=i,requested_contact=center,kind=kind,label=label,requested_velocity=velocity,requested_face=face,passed=bool(f['passed']),reason=v['reason'],position_error_m=f['position_error_m'],face_error_deg=f['face_error_deg'],velocity_error_mps=f['velocity_error_mps'],seconds=time.monotonic()-start)
    if not row['passed']:return row
    q,dq=map(np.asarray,(f['contact_q'],f['contact_qdot']));p=ac.pose(q,b,-1);M,Mi,J,A,g=cw.mobility(q,b)
    path=v['path'];fo=v['follow'];row.update(head_center=p['head'].tolist(),ball_center=(p['head']+cw.BALL_RADIUS*p['face']).tolist(),face=p['face'].tolist(),velocity=(J@dq).tolist(),omega=(A@dq).tolist(),window=path['window'],load_ratio=max(path['load_ratio'],fo['load_ratio']),clearance_m=min(path['clearance_m'],fo['clearance_m']),ready_q=qr.tolist(),contact_q=q.tolist(),contact_qdot=dq.tolist(),nominal_follow_q=fo['end'],prep_mode='direct')
    return row

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=3);a=p.parse_args();d=json.load(open(a.base));assert d['complete'];_,pop=sample_population(1051,44);jobs=[];readies=[]
    for i,pid in enumerate(d['profile_ids']):
        b=pop[pid].body;r=[x for x in d['rows'] if x['profile']==i and x['passed']]
        ready=racket.ready_pose(b,np)
        def score(x):
            q=np.asarray(x['ready_q']);p=ac.pose(q,b,-1);return np.linalg.norm(p['head']-ready)+.03*np.linalg.norm(p['face']-[1.,0.,0.])-.15*min(.05,cw.clearance(q,b,-1))
        qr=np.asarray(min(r,key=score)['ready_q']);readies.append(qr.tolist());scale=b.height/1.83
        for y in (0.,-.7,-1.0):
            for z in (.65,1.,1.35):
                center=[(.65 if y==0 else .55)*scale,y*scale,z*scale]
                jobs.append((i,b,qr,center,'block',[1.5,0.,-.5],[.85,0.,.525]))
                if y<0:jobs.append((i,b,qr,center,'sweep',[7.,0.,4.],[.91,0.,.415]))
        for z in (1.,1.35):
            jobs.append((i,b,qr,[.55*scale,-1.*scale,z*scale],'fast_sweep',[15.,0.,6.],[.97,0.,.243]))
    print('jobs',len(jobs),flush=True);rows=[];start=time.monotonic()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futures=[ex.submit(work,j) for j in jobs]
        for n,f in enumerate(as_completed(futures),1):
            rows.append(f.result())
            if n%10==0 or n==len(jobs):
                out=dict(profile_ids=d['profile_ids'],signatures=d['signatures'],canonical_ready_q=readies,complete=n==len(jobs),scope='Separate exploratory side and central block joint study. One fixed eye-level q per profile, direct preparation time search; old timing solver gate disabled. Not yet enabled in rally.',rows=sorted(rows,key=lambda r:(r['profile'],r['label'],r['requested_contact'])))
                tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(out,indent=2)+'\n');tmp.replace(a.out)
                print(n,'of',len(jobs),'accepted',sum(r['passed'] for r in rows),'seconds',round(time.monotonic()-start),flush=True)
if __name__=='__main__':main()
