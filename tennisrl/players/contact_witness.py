"""Offline approximate constrained single-arm swing witnesses.

Explicitly provisional torso/limb geometry and generalized load limits.
Never interpret an optimizer failure as proof of anatomical impossibility.
"""
import numpy as np
from scipy.optimize import least_squares
from . import articulated_chain as chain,racket

# Broad conservative synthetic priors, not measured torque maxima.
BALL_RADIUS=.0335
MAX_WINDOW=.85
TRANSFER_S=.44
SWING_S=.14
FOLLOW_S=.18
# Joint acceleration / rate factor (s^-1).
ACCEL_RATIO=16.
POINT_MASS_FRACTIONS=np.array([.40,.027,.016,.006])
RACKET_MASS=.32

def torso_frame(q):
    return chain.rz(q[0]+q[1])@chain.ry(q[2])@chain.rx(q[3])

def clearance(q,body,hand):
    """Minimum signed conservative clearance against torso/head and own arm.

    Torso is an oriented elliptical capsule approximation. Upper arm starts
    inside the shoulder attachment: exempt only its first 9 cm.
    """
    p=chain.pose(q,body,hand);R=torso_frame(q);origin=p['pelvis']
    h=body.height;top=(body.shoulder_height_fraction-.53)*h
    rx=.078*h;ry=max(.10,body.shoulder_width/2-.035)
    zlo=-.06*h;zhi=top+.025*h
    # Elliptical column with rounded ends, conservative approximate signed gap.
    def torso(points,r):
        x=(points-origin)@R
        z=np.clip(x[...,2],zlo,zhi);dz=x[...,2]-z
        return (np.sqrt((x[...,0]/(rx+r))**2+(x[...,1]/(ry+r))**2+(dz/(.045+r))**2)-1)*min(rx,ry)
    head=origin+R@np.array([0.,0.,top+.10*h]);head_radius=.058*h
    def sample(a,b,skip=0.):
        d=np.linalg.norm(b-a);f=np.linspace(min(.99,skip/max(d,1e-8)),1.,9);return a+f[:,None]*(b-a)
    arm=sample(p['shoulder'],p['elbow'],.09)
    fore=sample(p['elbow'],p['wrist'])
    shaft=sample(p['wrist'],p['head'])
    # Stringbed approximated by a disk in racket plane, 9 cm radius around head.
    sh=p['head']-p['wrist'];sh=sh/max(np.linalg.norm(sh),1e-8);side=np.cross(p['face'],sh);angles=np.linspace(0,2*np.pi,12,endpoint=False)
    rim=p['head']+.09*(np.cos(angles)[:,None]*sh+np.sin(angles)[:,None]*side)
    gaps=[]
    for pts,r in ((arm,.037),(fore,.032),(shaft,.014),(rim,.009)):
        gaps.extend(torso(pts,r).tolist());gaps.extend((np.linalg.norm(pts-head,axis=1)-head_radius-r).tolist());gaps.extend((pts[:,2]-r).tolist())
    # Nonadjacent racket shaft vs upper arm; forearm/wrist attachment exempt.
    gaps.extend((np.linalg.norm(arm[:,None,:]-shaft[None,:,:],axis=-1)-.05).ravel().tolist())
    return float(min(gaps))

def _com(q,body,hand):
    p=chain.pose(q,body,hand);R=torso_frame(q)
    return np.stack((p['pelvis']+R@np.array([0.,0.,.16*body.height]),
        .57*p['shoulder']+.43*p['elbow'],.57*p['elbow']+.43*p['wrist'],
        p['wrist'],.65*p['head']+.35*p['wrist']))

def generalized_load(q,dq,ddq,body,hand):
    """Point-mass inverse-dynamics proxy, including Jdot*dq and gravity.

    Rotational inertia diagonal is a documented approximation, not a
    validated musculoskeletal inverse dynamics model.
    """
    eps=1e-5;basis=np.eye(12)*eps
    J=np.stack([(_com(q+d,body,hand)-_com(q-d,body,hand))/(2*eps) for d in basis],axis=-1)
    dt=1e-4
    conv=(_com(q+dt*dq,body,hand)-2*_com(q,body,hand)+_com(q-dt*dq,body,hand))/dt**2
    acc=np.einsum('mij,j->mi',J,ddq)+conv+np.array([0.,0.,9.81])
    masses=np.r_[POINT_MASS_FRACTIONS*body.mass,RACKET_MASS]
    inertia=np.array([5.,2.5,2.,2.,0.,.10,.10,.025,.04,.003,.006,.006])*body.mass/78
    return np.einsum('mij,mi,m->j',J,acc,masses)+inertia*ddq

def limits(body):
    return np.array([180,120,120,120,2.5*78*9.81,100,100,70,65,30,22,22])*body.mass/78

def ready_fit(q0,body,hand):
    lo,hi,_,_=chain.bounds(body);target=racket.ready_pose(body,np)
    # Current model tracks head origin, not complete ready q; find a
    # collision-free compatible eye-level starting pose.
    starts=[q0,(lo+hi)/2]
    for guess in starts:
        def res(q):
            p=chain.pose(q,body,hand)
            return np.r_[p['head']-target,.05*(p['face']-np.array([1.,0.,0.])),.0004*(q-q0)]
        q=least_squares(res,np.clip(guess,lo+1e-7,hi-1e-7),bounds=(lo,hi),max_nfev=110).x
        if np.linalg.norm(chain.pose(q,body,hand)['head']-target)<=.02 and clearance(q,body,hand)>=0:return q
    return None

def validate_path(fit,body,hand,n=41,load_samples=9):
    lo,hi,rates,trunk=chain.bounds(body);q0=np.asarray(fit['path']['q'][0]);qend=np.asarray(fit['contact_q']);dqend=np.asarray(fit['contact_qdot'])
    qr=ready_fit(q0,body,hand)
    if qr is None:return dict(passed=False,reason='ready_pose')
    # C2 transfer, constant swing acceleration (same solver), smooth nominal
    # follow-through brake. All vector trajectories checked independently.
    u=np.linspace(0,1,n);d=q0-qr
    qtr=qr+(10*u**3-15*u**4+6*u**5)[:,None]*d
    vtr=(30*u**2-60*u**3+30*u**4)[:,None]*d/TRANSFER_S
    atr=(60*u-180*u**2+120*u**3)[:,None]*d/TRANSFER_S**2
    qsw=q0+.5*u[:,None]**2*SWING_S*dqend;vsw=u[:,None]*dqend;asw=np.broadcast_to(dqend/SWING_S,qsw.shape)
    qfo=qend+(u-.5*u*u)[:,None]*FOLLOW_S*dqend;vfo=(1-u)[:,None]*dqend;afo=np.broadcast_to(-dqend/FOLLOW_S,qfo.shape)
    q=np.concatenate((qtr,qsw,qfo));v=np.concatenate((vtr,vsw,vfo));a=np.concatenate((atr,asw,afo))
    if np.any(q<lo-1e-7) or np.any(q>hi+1e-7):return dict(passed=False,reason='range')
    if np.any(abs(v)>rates+1e-7) or np.max(abs(v[:,0]+v[:,1]))>trunk+1e-7:return dict(passed=False,reason='rate')
    if np.any(abs(a)>rates*ACCEL_RATIO+1e-7):return dict(passed=False,reason='acceleration')
    clear=min(clearance(qq,body,hand) for qq in q)
    if clear<.004:return dict(passed=False,reason='collision',clearance_m=clear)
    ix=np.unique(np.concatenate([np.linspace(i*n,(i+1)*n-1,load_samples).round().astype(int) for i in range(3)]))
    load=max(np.max(abs(generalized_load(q[i],v[i],a[i],body,hand))/limits(body)) for i in ix)
    if load>1:return dict(passed=False,reason='load_proxy',load_ratio=float(load),clearance_m=clear)
    # Racket contact frame angular velocity for small stringbed contact offsets.
    def frame(x):
        p=chain.pose(x,body,hand);shaft=p['head']-p['wrist'];shaft/=np.linalg.norm(shaft);return np.column_stack((shaft,np.cross(p['face'],shaft),p['face']))
    F=frame(qend);eps=1e-5;Fd=(frame(qend+eps*dqend)-frame(qend-eps*dqend))/(2*eps);A=Fd@F.T;A=(A-A.T)/2;omega=np.array([A[2,1],A[0,2],A[1,0]])
    return dict(passed=True,reason='ok',clearance_m=clear,load_ratio=float(load),ready_q=qr.tolist(),contact_q=qend.tolist(),contact_qdot=dqend.tolist(),racket_omega=omega.tolist(),minimum_window_s=TRANSFER_S+SWING_S,nominal_follow_q=qfo[-1].tolist())

def fit_witness(center,normal,velocity,body,hand=-1,starts=10):
    # kinematic head target is string-face point, not ball center.
    face=np.asarray(normal);face/=np.linalg.norm(face);head=np.asarray(center)-BALL_RADIUS*face
    return chain.fit_contact(head,face,np.asarray(velocity),body,hand,racket.ready_pose(body,np),np.zeros(4),MAX_WINDOW,duration=SWING_S,starts=starts,segment_bounds=True,
        validator=lambda f:validate_path(f,body,hand))

def mobility(q,body,hand=-1):
    """Generalized inertia proxy and head/angular Jacobians at contact."""
    eps=1e-5;basis=np.eye(12)*eps
    J=np.stack([(_com(q+d,body,hand)-_com(q-d,body,hand))/(2*eps) for d in basis],axis=-1)
    mass=np.r_[POINT_MASS_FRACTIONS*body.mass,RACKET_MASS]
    inertia=np.array([5.,2.5,2.,2.,0.,.10,.10,.025,.04,.003,.006,.006])*body.mass/78
    M=np.einsum('mij,mik,m->jk',J,J,mass)+np.diag(inertia)
    def frame(x):
        p=chain.pose(x,body,hand);shaft=p['head']-p['wrist'];shaft/=np.linalg.norm(shaft);return np.column_stack((shaft,np.cross(p['face'],shaft),p['face']))
    F=frame(q);angular=[]
    for d in basis:
        A=(frame(q+d)-frame(q-d))/(2*eps)@F.T;A=(A-A.T)/2;angular.append([A[2,1],A[0,2],A[1,0]])
    gravity=np.einsum('mij,mi,m->j',J,np.broadcast_to([0.,0.,9.81],(5,3)),mass)
    return M,np.linalg.inv(M),chain.jacobian(q,body,hand),np.array(angular).T,gravity
