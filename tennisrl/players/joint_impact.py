"""Passive impact on an articulated point-mass mobility proxy.

Normal restitution and Coulomb cone enforced simultaneously; sample the
sliding boundary plus sticking and normal-only candidates and take the
minimum-energy admissible impulse. No target-driven energy injection.
"""
import jax
import jax.numpy as jnp
import numpy as np
from . import contact_witness as cw

def impulse_solve(slip,n,W,restitution,friction,xp=np):
    un=xp.dot(slip,n)
    axis=xp.where(xp.abs(n[2])<.9,xp.array([0.,0.,1.]),xp.array([0.,1.,0.]))
    t1=xp.cross(n,axis);t1=t1/xp.maximum(xp.linalg.norm(t1),1e-8);t2=xp.cross(n,t1)
    a=xp.arange(32)*2*xp.pi/32
    tangent=xp.cos(a)[:,None]*t1+xp.sin(a)[:,None]*t2
    rays=xp.concatenate((n[None,:],n[None,:]+friction*tangent),axis=0)
    denom=rays@W@n
    target=(1+restitution)*un
    candidates=rays*(target/xp.maximum(denom,1e-8))[:,None]
    stick=xp.linalg.solve(W+xp.eye(3,dtype=W.dtype)*1e-9,slip+restitution*un*n)
    candidates=xp.concatenate((candidates,stick[None,:]),axis=0)
    jn=candidates@n;jt=candidates-jn[:,None]*n
    restitution_error=xp.abs((candidates@W@n)-target)
    de=.5*xp.sum((candidates@W)*candidates,axis=1)-candidates@slip
    valid=(un>1e-7)&(jn>=0)&(xp.linalg.norm(jt,axis=-1)<=friction*jn+1e-6)&(restitution_error<=1e-4)&(de<=1e-5)
    ix=xp.argmin(xp.where(valid,de,xp.inf));return xp.where(xp.any(valid),candidates[ix],xp.zeros_like(n)),xp.any(valid)

def pose(q,b):
    # Exact reference right-arm FK; mirrored coordinates are handled outside.
    def rx(a):
        c,s=jnp.cos(a),jnp.sin(a);return jnp.array([[1.,0.,0.],[0.,c,-s],[0.,s,c]])
    def ry(a):
        c,s=jnp.cos(a),jnp.sin(a);return jnp.array([[c,0.,s],[0.,1.,0.],[-s,0.,c]])
    def rz(a):
        c,s=jnp.cos(a),jnp.sin(a);return jnp.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
    R=rz(q[0]+q[1])@ry(q[2])@rx(q[3]);pelvis=jnp.array([0.,0.,q[4]])
    shoulder=pelvis+R@jnp.array([0.,-b.shoulder_width/2,(b.shoulder_height_fraction-.53)*b.height])
    arm=jnp.maximum(.2,(b.wingspan-b.shoulder_width)/2)*(1+b.arm_asymmetry)
    upper=R@rz(q[5])@ry(q[6])@rx(q[7]);elbow=shoulder+upper@jnp.array([.48*arm,0.,0.])
    fore=upper@rz(-q[8]);wrist=elbow+fore@jnp.array([.52*arm,0.,0.])
    F=fore@rx(q[9])@ry(q[10])@rz(q[11]);head=wrist+F@jnp.array([b.racket_reach,0.,0.])
    return pelvis,R,shoulder,elbow,wrist,head,F[:,2]

def clearance(q,b):
    pelvis,R,shoulder,elbow,wrist,head,face=pose(q,b);h=b.height;top=(b.shoulder_height_fraction-.53)*h
    rx=.078*h;ry=jnp.maximum(.10,b.shoulder_width/2-.035);zlo=-.06*h;zhi=top+.025*h
    cranium=pelvis+R@jnp.array([0.,0.,top+.10*h]);head_radius=.058*h
    def sample(a,b,skip):
        f=jnp.linspace(jnp.minimum(.99,skip/jnp.maximum(jnp.linalg.norm(b-a),1e-8)),1.,9);return a+f[:,None]*(b-a)
    arm=sample(shoulder,elbow,.09);fore=sample(elbow,wrist,0.);shaft=sample(wrist,head,0.)
    sh=(head-wrist)/jnp.maximum(jnp.linalg.norm(head-wrist),1e-8);side=jnp.cross(face,sh);a=jnp.arange(12)*2*jnp.pi/12
    rim=head+.09*(jnp.cos(a)[:,None]*sh+jnp.sin(a)[:,None]*side)
    def gap(points,r):
        x=(points-pelvis)@R;dz=x[:,2]-jnp.clip(x[:,2],zlo,zhi)
        g=(jnp.sqrt((x[:,0]/(rx+r))**2+(x[:,1]/(ry+r))**2+(dz/(.045+r))**2)-1)*jnp.minimum(rx,ry)
        return jnp.minimum(jnp.min(g),jnp.minimum(jnp.min(jnp.linalg.norm(points-cranium,axis=1)-head_radius-r),jnp.min(points[:,2]-r)))
    return jnp.min(jnp.stack((gap(arm,.037),gap(fore,.032),gap(shaft,.014),gap(rim,.009),jnp.min(jnp.linalg.norm(arm[:,None,:]-shaft[None,:,:],axis=-1)-.05))))

def postimpact(q,dq,M,gravity,lo,hi,rates,trunk,torque,b,capacity):
    # Follow-through from the *actual* post-impact generalized velocity.
    # Contact-local load proxy; geometry and rates sampled across path.
    duration=cw.FOLLOW_S/capacity;u=jnp.linspace(0.,1.,17)
    qs=q+(u-.5*u*u)[:,None]*duration*dq
    ddq=-dq/duration
    bounds=jnp.all(qs>=lo-1e-6)&jnp.all(qs<=hi+1e-6)
    rate=jnp.all(jnp.abs(dq)<=rates*capacity+1e-5)&(jnp.abs(dq[0]+dq[1])<=trunk*capacity+1e-5)
    accel=jnp.all(jnp.abs(ddq)<=rates*cw.ACCEL_RATIO*capacity)
    loads=jnp.all(jnp.abs(M@ddq+gravity)<=torque*capacity)
    clear=jnp.min(jax.vmap(lambda p:clearance(p,b))(qs))>=.004
    return bounds&rate&accel&loads&clear,pose(qs[-1],b)[5],duration
