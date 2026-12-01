"""JAX building blocks for future batched conditional joint impact.

This is a certificate verifier and bounded inverse-rate kernel, not yet an
online pose search. It uses analytic autodiff of the same point-mass model.
"""
from functools import partial
import jax,jax.numpy as jnp
from . import contact_witness as cw,joint_impact as ji

def coms(q,b):
    pelvis,R,shoulder,elbow,wrist,head,_=ji.pose(q,b)
    return jnp.stack((pelvis+R@jnp.array([0.,0.,.16*b.height]),.57*shoulder+.43*elbow,.57*elbow+.43*wrist,wrist,.65*head+.35*wrist))

def generalized_load(q,dq,ddq,b):
    def x(qq):return coms(qq,b)
    J=jax.jacfwd(x)(q)
    conv=jax.jvp(lambda qq:jax.jvp(x,(qq,),(dq,))[1],(q,),(dq,))[1]
    acc=jnp.einsum('mij,j->mi',J,ddq)+conv+jnp.array([0.,0.,9.81])
    masses=jnp.concatenate((jnp.asarray(cw.POINT_MASS_FRACTIONS)*b.mass,jnp.array([cw.RACKET_MASS])))
    inertia=jnp.array([5.,2.5,2.,2.,0.,.10,.10,.025,.04,.003,.006,.006])*b.mass/78
    return jnp.einsum('mij,mi,m->j',J,acc,masses)+inertia*ddq

def direct(qr,q,dq,T,n):
    u=jnp.linspace(0.,1.,n)[:,None];d=q-qr
    h=10*u**3-15*u**4+6*u**5;hd=30*u**2-60*u**3+30*u**4;hdd=60*u-180*u**2+120*u**3
    g=-4*u**3+7*u**4-3*u**5;gd=-12*u**2+28*u**3-15*u**4;gdd=-24*u+84*u**2-60*u**3
    return qr+h*d+T*g*dq,hd*d/T+gd*dq,hdd*d/T**2+gdd*dq/T

def curve(qr,q,dq,T,cap,via,mode,n):
    if mode=='direct':
        Q,V,D=direct(qr,q,dq,T,n);return Q,V,D,((0,n,T/(n-1)),)
    if mode=='via':
        S=jnp.maximum(.14/cap,.32*T);A=T-S
        x=direct(qr,via,jnp.zeros(12),A,n);y=direct(via,q,dq,S,n)
        return *(jnp.concatenate((a,b)) for a,b in zip(x,y)),((0,n,A/(n-1)),(n,2*n,S/(n-1)))
    S=cw.SWING_S/cap;A=T-S;u=jnp.linspace(0.,1.,n)[:,None];q0=q-.5*S*dq;d=q0-qr
    h=10*u**3-15*u**4+6*u**5;hd=30*u**2-60*u**3+30*u**4;hdd=60*u-180*u**2+120*u**3
    return jnp.concatenate((qr+h*d,q0+.5*u*u*S*dq)),jnp.concatenate((hd*d/A,u*dq)),jnp.concatenate((hdd*d/A**2,jnp.broadcast_to(dq/S,(n,12)))),((0,n,A/(n-1)),(n,2*n,S/(n-1)))

def check_samples(Q,V,D,groups,b,cap,lo,hi,rates,trunk,torque,load_count,segments):
    check=jnp.all(Q>=lo-1e-6)&jnp.all(Q<=hi+1e-6)&jnp.all(abs(V)<=rates*cap+1e-6)&(jnp.max(abs(V[:,0]+V[:,1]))<=trunk*cap+1e-6)&jnp.all(abs(D)<=rates*cw.ACCEL_RATIO*cap+1e-6)
    if segments:
        _,_,shoulder,elbow,wrist,head,_=jax.vmap(lambda q:ji.pose(q,b))(Q)
        check=check&(jnp.min(head[:,2])>=.04)&(jnp.max(head[:,2])<=b.height+b.overhead_clearance+.1)
        for i,j,dt in groups:
            check=check&(jnp.max(jnp.linalg.norm(jnp.diff(head[i:j],axis=0),axis=1))/dt<=b.racket_max_speed*cap+1e-5)
            for arr,limit in ((shoulder,3.8),(elbow,7.5),(wrist,12.6)):
                check=check&(jnp.max(jnp.linalg.norm(jnp.diff(arr[i:j,:2],axis=0),axis=1))/dt<=limit*cap+1e-5)
    clear=jnp.min(jax.vmap(lambda q:ji.clearance(q,b))(Q));ix=jnp.concatenate([jnp.linspace(i,j-1,load_count).round().astype(jnp.int32) for i,j,_ in groups])
    loads=jax.vmap(lambda q,v,d:generalized_load(q,v,d,b))(Q[ix],V[ix],D[ix])
    ratio=jnp.max(abs(loads)/(torque*cap))
    return check&(clear>=.004)&(ratio<=1.),clear,ratio

@partial(jax.jit,static_argnames=('mode','n','load_count'))
def verify_paths(qr,q,dq,dq_after,T,cap,via,b,lo,hi,rates,trunk,torque,mode='direct',n=241,load_count=41):
    Q,V,D,groups=curve(qr,q,dq,T,cap,via,mode,n);pre=check_samples(Q,V,D,groups,b,cap,lo,hi,rates,trunk,torque,load_count,True)
    duration=cw.FOLLOW_S/cap;u=jnp.linspace(0.,1.,n)[:,None];Q=q+(u-.5*u*u)*duration*dq_after;V=(1-u)*dq_after;D=jnp.broadcast_to(-dq_after/duration,Q.shape)
    post=check_samples(Q,V,D,((0,n,duration/(n-1)),),b,cap,lo,hi,rates,trunk,torque,load_count,False)
    return jnp.stack((pre[0]&post[0],pre[1],post[1],pre[2],post[2]))

@jax.jit
def bounded_rates(J,target,prior,lo,hi,rates):
    """Projected accelerated gradient, conservative solution candidate.

    Residual and physical path still require verification. This is not
    a claim of convergence for all rank-deficient or box-constrained states.
    """
    reg=(.018/jnp.maximum(rates,1e-6))**2
    L=jnp.sum(J*J)+jnp.max(reg)+1e-6
    # Damped inverse gives a good feasible-box starting estimate.
    init=prior+J.T@jnp.linalg.solve(J@J.T+1e-5*jnp.eye(3),target-J@prior);init=jnp.clip(init,lo,hi)
    def step(i,carry):
        x,y,t=carry;grad=J.T@(J@y-target)+reg*(y-prior);new=jnp.clip(y-grad/L,lo,hi);nt=(1+jnp.sqrt(1+4*t*t))/2
        return new,new+((t-1)/nt)*(new-x),nt
    x,_,_=jax.lax.fori_loop(0,96,step,(init,init,jnp.float32(1.)))
    return x,jnp.linalg.norm(J@x-target)
