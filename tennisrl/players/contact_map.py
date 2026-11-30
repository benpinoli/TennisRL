"""JAX-compatible, witness-supported central compact contact patches.

Only exact mapped synthetic bodies are enabled. Old shells are untouched.
The stringbed patch is local: no interpolation across missing cells.
"""
from typing import NamedTuple
import numpy as np

NORMAL_TOL=.025 # discrete contact-plane tolerance (m), pilot
TANGENT_TOL=.055 # verified small stringbed patch inside checked .09 m disk
READY_TOL=.035
SIGNATURE_FIELDS=("height","mass","wingspan","shoulder_width","racket_reach","arm_asymmetry","jump_height","shoulder_height_fraction","crouch_shoulder_fraction","overhead_clearance","backhand_hands")

class ContactMap(NamedTuple):
    signatures:object
    center:object
    face:object
    velocity:object
    omega:object
    window:object
    load:object
    valid:object
    family:object
    q:object
    dq:object
    M:object
    Minv:object
    J:object
    Jomega:object
    gravity:object
    lo:object
    hi:object
    rates:object
    trunk:object
    torque:object
    prep_windows:object
    prep_loads:object
    joint_timing_difficulty:object

def load(path,joint_timing_difficulty=None):
    import json
    from . import contact_witness as cw,articulated_chain as chain
    from .profiles import sample_population
    data=json.load(open(path))
    if joint_timing_difficulty is None:joint_timing_difficulty=data.get("joint_timing_difficulty",False)
    assert data['complete']
    groups=[[r for r in data['rows'] if r['profile']==i and r['passed']] for i in range(len(data['signatures']))]
    count=max(1,max(map(len,groups)));n=len(groups)
    center=np.zeros((n,count,3),np.float32);face=np.zeros_like(center);face[:,:,0]=1
    velocity=np.zeros_like(center);omega=np.zeros_like(center);window=np.ones((n,count),np.float32)
    prep_windows=np.ones((n,count,5),np.float32);prep_loads=np.full_like(prep_windows,np.inf);load=np.ones_like(window);valid=np.zeros((n,count),bool);family=np.zeros((n,count),np.int32)
    q=np.zeros((n,count,12),np.float32);dq=np.zeros_like(q);M=np.broadcast_to(np.eye(12,dtype=np.float32),(n,count,12,12)).copy();Minv=M.copy();J=np.zeros((n,count,3,12),np.float32);Jomega=J.copy();gravity=np.zeros_like(q)
    lo=np.zeros((n,12),np.float32);hi=lo.copy();rates=lo.copy();trunk=np.zeros(n,np.float32);torque=lo.copy()
    _,pop=sample_population(1051,44)
    for i,g in enumerate(groups):
        b=pop[data['profile_ids'][i]].body;lo[i],hi[i],rates[i],trunk[i]=chain.bounds(b);torque[i]=cw.limits(b)
        for j,r in enumerate(sorted(g,key=lambda r:(r['kind'],*r['requested_contact']))):
            q[i,j]=r['contact_q'];dq[i,j]=r['contact_qdot'];M[i,j],Minv[i,j],J[i,j],Jomega[i,j],gravity[i,j]=cw.mobility(np.asarray(r['contact_q']),b)
            assert np.all(np.linalg.eigvalsh(M[i,j])>0)
            center[i,j]=r['ball_center'];face[i,j]=r['face'];velocity[i,j]=r['velocity'];omega[i,j]=r['omega'];window[i,j]=r['window'];load[i,j]=r['load_ratio'];valid[i,j]=True;family[i,j]=int(r['kind']=='sweep')
            paths=[dict(window=r['window'],load_ratio=r['load_ratio'])]+r.get('prep_alternatives',[])
            assert len(paths)<=5
            for k,p in enumerate(paths):prep_windows[i,j,k]=p['window'];prep_loads[i,j,k]=p.get('capacity_floor',p['load_ratio'])
    return ContactMap(np.asarray([[getattr(pop[i].body,k) for k in SIGNATURE_FIELDS] for i in data['profile_ids']],np.float32),center,face,velocity,omega,window,load,valid,family,q,dq,M,Minv,J,Jomega,gravity,lo,hi,rates,trunk,torque,prep_windows,prep_loads,np.bool_(joint_timing_difficulty))

def profile_index(m,body,xp=np):
    sig=xp.stack(tuple(xp.asarray(getattr(body,k)) for k in SIGNATURE_FIELDS))
    err=xp.max(xp.abs(m.signatures-sig)/xp.maximum(1.,xp.abs(m.signatures)),axis=-1)
    i=xp.argmin(err);return i,err[i]<1e-5

def profile(m,body,handedness,xp=np):
    i,ok=profile_index(m,body,xp)
    reflect=xp.asarray([1.,handedness,1.]);axial=xp.asarray([handedness,1.,handedness])
    return m.center[i]*reflect,m.face[i]*reflect,m.velocity[i]*reflect,m.omega[i]*axial,m.window[i],m.load[i],m.valid[i]&ok,m.family[i]

def families(family,bounces,xp=np):
    # Sweep is a one-hand compact upward forehand, never the two-hand drive.
    kinds=xp.where(bounces==0,5,xp.where(family==0,2,0)).astype(xp.int32)
    allowed=(bounces>0)|(family==0)
    return kinds,allowed

def inside(center,face,point,xp=np):
    delta=point-center;normal=xp.sum(delta*face,axis=-1);tan=delta-normal[...,None]*face
    return (xp.abs(normal)<=NORMAL_TOL)&(xp.linalg.norm(tan,axis=-1)<=TANGENT_TOL)

def options(m,z,body,handedness,hitter,bounces,xp=np):
    center,normal,_,_,_,_,valid,fam=profile(m,body,handedness,xp)
    kinds,allowed=families(fam,bounces,xp);points=xp.concatenate((center[:,:2],xp.full_like(center[:,2:3],z)),axis=-1)
    eligible=valid&allowed&inside(center,normal,points,xp)
    offsets=center[:,:2]*(1-2*hitter)
    # Conservative planner tolerance; actual check uses the oriented disk.
    widths=xp.full_like(center[:,0],2*NORMAL_TOL)
    return offsets,widths,widths,eligible,kinds

def match(m,local,body,handedness,bounces,xp=np):
    center,normal,_,_,_,_,valid,fam=profile(m,body,handedness,xp);kinds,allowed=families(fam,bounces,xp)
    return valid&allowed&inside(center,normal,local,xp),kinds

def readiness(m,body,handedness,origin,impairment,xp=np):
    from . import racket
    _,_,_,_,window,load,valid,_=profile(m,body,handedness,xp)
    capacity=1.-.25*impairment[1]-.15*impairment[2]
    # Retimed nominal joint path; no speed increase. Reject if proxy load
    # already exceeds derated capacity. A complete joint ready state is not
    # tracked yet, so extension is conditional on compatible neutral head.
    ready=xp.linalg.norm(origin-racket.ready_pose(body,xp))<=READY_TOL
    i,_=profile_index(m,body,xp)
    # A faster path may require more load. Keep the original and choose the
    # shortest certified witness affordable for this fatigue capacity.
    nominal=xp.min(xp.where(m.prep_loads[i]<=capacity,m.prep_windows[i],xp.inf),axis=-1)
    return xp.where(valid&ready,nominal/xp.maximum(capacity,.1),xp.inf)


def for_player(world,player,xp=np):
    m=world.contact_map
    if m is None:return None
    return m._replace(valid=m.valid&((world.contact_map_side<0)|(world.contact_map_side==player))&(xp.abs(world.ball.radius-.0335)<1e-5))

def ready_vector(ordinary,m,body,handedness,origin,impairment,xp=np):
    if m is None:return ordinary
    return xp.concatenate((ordinary[:8],readiness(m,body,handedness,origin,impairment,xp)))

def dynamics(m,body,xp=np):
    i,_=profile_index(m,body,xp)
    return m.q[i],m.dq[i],m.M[i],m.Minv[i],m.J[i],m.Jomega[i],m.gravity[i],m.lo[i],m.hi[i],m.rates[i],m.trunk[i],m.torque[i]
