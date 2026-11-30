"""Time search for physically bounded preparation trajectories.

Hold the contact pose and velocity fixed. Search two trajectory families from
the same witnessed eye-level configuration. A passing time is a constructive
upper bound, not a proof of globally minimum preparation time.
"""
import numpy as np
from . import articulated_chain as ac,contact_witness as cw

SEGMENT_LIMITS={"shoulder":3.8,"elbow":7.5,"wrist":12.6}

def direct_path(qr,q,dq,T,n):
    """Quintic Hermite: q(0)=qr, dq(0)=ddq(0)=0, q(T)=q, dq(T)=dq, ddq(T)=0."""
    u=np.linspace(0.,1.,n)[:,None];d=q-qr
    h=10*u**3-15*u**4+6*u**5
    hd=30*u**2-60*u**3+30*u**4
    hdd=60*u-180*u**2+120*u**3
    g=-4*u**3+7*u**4-3*u**5
    gd=-12*u**2+28*u**3-15*u**4
    gdd=-24*u+84*u**2-60*u**3
    return qr+h*d+T*g*dq,hd*d/T+gd*dq,hdd*d/T**2+gdd*dq/T

def staged_path(qr,q,dq,T,n):
    """Same V15 swing endpoint and duration, shorter/longer takeback."""
    S=cw.SWING_S;A=T-S
    if A<=0:raise ValueError("transfer duration must be positive")
    u=np.linspace(0.,1.,n)[:,None];q0=q-.5*S*dq;d=q0-qr
    Q=qr+(10*u**3-15*u**4+6*u**5)*d
    V=(30*u**2-60*u**3+30*u**4)*d/A
    D=(60*u-180*u**2+120*u**3)*d/A**2
    return np.concatenate((Q,q0+.5*u*u*S*dq)),np.concatenate((V,u*dq)),np.concatenate((D,np.broadcast_to(dq/S,Q.shape)))

def validate(qr,q,dq,T,mode,body,n=41,load_samples=9):
    lo,hi,rates,trunk=ac.bounds(body);path=direct_path if mode=="direct" else staged_path
    Q,V,D=path(qr,q,dq,T,n)
    if not (np.allclose(Q[0],qr,atol=1e-9) and np.allclose(V[0],0,atol=1e-9) and np.allclose(Q[-1],q,atol=1e-9) and np.allclose(V[-1],dq,atol=1e-9)):
        raise AssertionError("preparation boundary conditions")
    if np.any(Q<lo-1e-7) or np.any(Q>hi+1e-7):return None,"range"
    if np.any(abs(V)>rates+1e-7) or np.max(abs(V[:,0]+V[:,1]))>trunk+1e-7:return None,"rate"
    if np.any(abs(D)>rates*cw.ACCEL_RATIO+1e-7):return None,"acceleration"
    poses=[ac.pose(qq,body,-1) for qq in Q]
    if mode=="direct":groups=[(0,n,T/(n-1))]
    else:groups=[(0,n,(T-cw.SWING_S)/(n-1)),(n,2*n,cw.SWING_S/(n-1))]
    # Enforce segment envelope through preparation, not just at impact.
    head=np.stack([p["head"] for p in poses])
    if np.min(head[:,2])<.04 or np.max(head[:,2])>body.height+body.overhead_clearance+.1:return None,"head_height"
    for start,end,dt in groups:
        if np.max(np.linalg.norm(np.diff(head[start:end],axis=0),axis=1))/dt>body.racket_max_speed+1e-6:return None,"head_speed"
        for seg,limit in SEGMENT_LIMITS.items():
            arr=np.stack([p[seg][:2] for p in poses[start:end]])
            if np.max(np.linalg.norm(np.diff(arr,axis=0),axis=1))/dt>limit+1e-6:return None,"segment_speed"
    clear=min(cw.clearance(qq,body,-1) for qq in Q)
    if clear<.004:return None,"collision"
    ix=np.unique(np.concatenate([np.linspace(start,end-1,load_samples).round().astype(int) for start,end,_ in groups]))
    load=max(np.max(abs(cw.generalized_load(Q[i],V[i],D[i],body,-1))/cw.limits(body)) for i in ix)
    if load>1:return None,"load"
    head=np.stack([p["head"] for p in poses]);length=float(np.linalg.norm(np.diff(head,axis=0),axis=1).sum())
    return dict(mode=mode,window=float(T),load_ratio=float(load),clearance_m=float(clear),path_length_m=length),"ok"

def nominal_follow(q,dq,body,n=241,load_samples=41):
    u=np.linspace(0,1,n)[:,None];Q=q+(u-.5*u*u)*cw.FOLLOW_S*dq;V=(1-u)*dq;D=-dq/cw.FOLLOW_S
    ix=np.linspace(0,n-1,load_samples).round().astype(int)
    return max(np.max(abs(cw.generalized_load(Q[i],V[i],D,body,-1))/cw.limits(body)) for i in ix)
