"""E33: conservative deployment approximation from development certificates only.

Do not use held-out contact certificates. Convert actual fatigue-conditioned
motion into a reusable nominal trajectory, validate it and its no-impact
braking path, and retain the V16 templates unchanged.
"""
import argparse,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from tennisrl.players import inverse_impact as ii,contact_witness as cw,articulated_chain as ac,racket
from tennisrl.players.profiles import sample_population

def convert(job):
    row,pr=job;b=pr.body;sol=row['solutions'][0];q,qr,dq,via=map(np.asarray,(sol['q'],sol['ready_q'],sol['dq'],sol['via']));c=sol['capacity'];mode=sol['mode'];kind=sol['kind'];M,Mi,J,A,g=cw.mobility(q,b);p=ac.pose(q,b,-1)
    for slow in (1.,.9,.8,.7):
        rate=dq/c*slow;T=sol['duration']*c/slow
        if np.linalg.norm(J@rate)>b.racket_max_speed*pr.strokes.racket_speed_fraction[kind]+1e-6:continue
        n=241;Q,V,D,groups=ii.curve(qr,q,rate,T,mode,1.,n,via)
        pre,why=ii.validate_samples(Q,V,D,groups,b,1.,41)
        if pre is None:continue
        u=np.linspace(0,1,n)[:,None];QQ=q+(u-.5*u*u)*cw.FOLLOW_S*rate;VV=(1-u)*rate;DD=np.broadcast_to(-rate/cw.FOLLOW_S,QQ.shape)
        post,why=ii.validate_samples(QQ,VV,DD,[(0,n,cw.FOLLOW_S/(n-1))],b,1.,41,False)
        if post is None:continue
        # Recheck nominal path at 481/81; same path geometry when retimed.
        n=481;Q,V,D,groups=ii.curve(qr,q,rate,T,mode,1.,n,via)
        pre,why=ii.validate_samples(Q,V,D,groups,b,1.,81)
        if pre is None:continue
        u=np.linspace(0,1,n)[:,None];QQ=q+(u-.5*u*u)*cw.FOLLOW_S*rate;VV=(1-u)*rate;DD=np.broadcast_to(-rate/cw.FOLLOW_S,QQ.shape)
        post,why=ii.validate_samples(QQ,VV,DD,[(0,n,cw.FOLLOW_S/(n-1))],b,1.,81,False)
        if post is None:continue
        ix=np.unique(np.concatenate([np.linspace(i,j-1,81).round().astype(int) for i,j,_ in groups]))
        xx=np.concatenate((Q[ix],QQ[np.linspace(0,n-1,81).round().astype(int)]));vv=np.concatenate((V[ix],VV[np.linspace(0,n-1,81).round().astype(int)]));aa=np.concatenate((D[ix],DD[np.linspace(0,n-1,81).round().astype(int)]))
        full=np.array([cw.generalized_load(x,y,z,b,-1) for x,y,z in zip(xx,vv,aa)]);grav=np.array([cw.generalized_load(x,np.zeros(12),np.zeros(12),b,-1) for x in xx]);lim=cw.limits(b)
        ratio=lambda cap:np.max(abs(cap*cap*(full-grav)+grav)/(cap*lim))
        floor=next((float(cap) for cap in np.linspace(.6,1.,41) if ratio(cap)<=1.),None)
        if floor is None:continue
        retimed=max(np.max(abs(cw.generalized_load(x,floor*y,floor*floor*z,b,-1))/(floor*lim)) for x,y,z in zip(xx,vv,aa))
        if retimed>1:continue
        center=p['head']+cw.BALL_RADIUS*p['face'];label='sweep' if kind==0 else 'cut'
        return dict(profile=row['state']['profile'],requested_contact=center.tolist(),kind=label,requested_velocity=(J@rate).tolist(),requested_face=p['face'].tolist(),passed=True,reason='ok',ball_center=center.tolist(),head_center=p['head'].tolist(),face=p['face'].tolist(),velocity=(J@rate).tolist(),omega=(A@rate).tolist(),window=T,load_ratio=1.,clearance_m=min(pre['clearance_m'],post['clearance_m']),ready_q=qr.tolist(),contact_q=q.tolist(),contact_qdot=rate.tolist(),nominal_follow_q=QQ[-1].tolist(),prep_alternatives=[dict(mode=mode,via=via.tolist(),window=T,load_ratio=float(ratio(1.)),capacity_floor=floor,retimed_load_ratio=float(retimed))],inverse_development_index=row['index'],nominal_slowdown=slow)
    return None

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('base','development','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();d=json.load(open(a.base));dev=json.load(open(a.development));assert dev['complete'];_,pop=sample_population(1051,44)
    jobs=[(row,pop[d['profile_ids'][row['state']['profile']]]) for row in dev['rows'] if row['solutions']];accepted=[];start=time.monotonic()
    with ProcessPoolExecutor(max_workers=4) as ex:
        fs=[ex.submit(convert,j) for j in jobs]
        for n,f in enumerate(as_completed(fs),1):
            r=f.result()
            if r is not None:accepted.append(r)
            if n%5==0 or n==len(fs):print(n,'/',len(fs),'compressed',len(accepted),'seconds',round(time.monotonic()-start),flush=True)
    d['rows']+=sorted(accepted,key=lambda r:(r['profile'],r['kind'],r['requested_contact'],r['inverse_development_index']));d['joint_timing_difficulty']=True;d['compression']=dict(source='E31 development capture only',input_certificates=len(jobs),accepted=len(accepted),same_v16_base=True,scope='Reusable nominal joint templates derived from incoming-conditioned inverse search. Not a live continuous optimizer.')
    a.out.write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
