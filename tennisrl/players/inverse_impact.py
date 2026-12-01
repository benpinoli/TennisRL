"""Offline incoming-conditioned inverse impact; exact final forward validation.

No training integration: a constructive certificate for one contact state.
The fixed-pose stage changes terminal rates; a second bounded IK stage
changes racket face and pose while holding the actual ball center fixed.
"""
from collections import Counter
import numpy as np
from scipy.optimize import lsq_linear,least_squares
from . import articulated_chain as ac,contact_witness as cw,joint_preparation as jp,joint_impact as ji,contact_map as cm,racket,strike_zone
from .fatigue import effective_fatigue,effective_body
from tennisrl.env.state import World
from tennisrl.physics import flight,Event
from tennisrl.physics.core import in_bounds

def invert_sticking(vin,win,n,W,j,radius,e):
    """Return required racket contact velocity for a prescribed impulse.

    W j = slip_pre + e * (slip_pre dot n) n for sticking.
    This is only a candidate; the forward Coulomb solver must agree.
    """
    wj=W@j
    slip=wj-e/(1+e)*(wj@n)*n
    return vin+np.cross(win,-radius*n)+slip

def batch_flight(launch,world,side,dt=1/60):
    """Vectorized RK4 prefilter. Exact reference flight is used for acceptance."""
    b,a,c=world.ball,world.air,world.court
    s=np.asarray(launch).copy();n=len(s);alive=np.ones(n,bool);legal=np.zeros(n,bool)
    def deriv(x):
        v=x[:,3:6];w=x[:,6:9];rel=v-np.asarray(a.wind);speed=np.linalg.norm(rel,axis=1);cr=np.cross(w,rel);cn=np.linalg.norm(cr,axis=1)
        lift=np.minimum(b.lift_slope*b.radius*cn/np.maximum(speed**2,1e-12),b.lift_limit);scale=.5*a.density*np.pi*b.radius**2/b.mass
        acc=np.array([0,0,-a.gravity])-scale*b.drag*speed[:,None]*rel+scale*(speed**2*lift/np.maximum(cn,1e-12))[:,None]*cr
        return np.concatenate((v,acc,-b.spin_decay*w),axis=1)
    for _ in range(int(5/dt)):
        if not alive.any():break
        ix=np.flatnonzero(alive);x=s[ix];k1=deriv(x);k2=deriv(x+dt*k1/2);k3=deriv(x+dt*k2/2);k4=deriv(x+dt*k3);y=x+dt*(k1+2*k2+2*k3+k4)/6
        ground=(y[:,2]<=b.radius)&(y[:,5]<0);cross=(x[:,0]*y[:,0]<=0)&(x[:,0]!=0)
        netfrac=np.clip(-x[:,0]/np.where(abs(y[:,0]-x[:,0])>1e-12,y[:,0]-x[:,0],1.),0,1);at=x+(y-x)*netfrac[:,None]
        net=cross&(abs(at[:,1])<=c.net_half_width+b.radius)&(at[:,2]-b.radius<=c.net_center_height+np.minimum(abs(at[:,1])/c.net_half_width,1.)*(c.net_side_height-c.net_center_height))
        gf=np.clip((b.radius-x[:,2])/np.where(abs(y[:,2]-x[:,2])>1e-12,y[:,2]-x[:,2],1.),0,1);land=x+(y-x)*gf[:,None]
        hit=ground&(~net|(gf<netfrac));legal[ix[hit]]=(land[hit,0]*side>=.15)&(land[hit,0]*side<=c.half_length-.15)&(abs(land[hit,1])<=c.half_width-.15)
        alive[ix[net|ground]]=False;s[ix]=y
    return legal

def desired_velocities(ballstate,forward,world):
    # Incoming position determines the physically relevant distance and height.
    # Generate broad ballistic proposals; actual drag/spin flight filters them.
    vs=[]
    for depth in (2.,5.5,9.5):
        for lateral in (-2.5,0.,2.5):
            target=np.array([forward*depth,lateral,world.ball.radius]);d=target-ballstate[:3]
            for t in (.55,.75,.95,1.2,1.5,1.85,2.2):
                for drag in (1.05,1.28):
                    for loft in (-.6,.5,1.7):
                        v=d/t;v[:2]*=drag;v[2]+=.5*world.air.gravity*t+loft
                        if v[0]*forward>1 and np.linalg.norm(v)<50:vs.append(v)
    return np.asarray(vs)

def curve(qr,q,dq,T,mode,cap,n,via=None):
    # Same V16 direct path or same two-stage form retimed by capacity.
    if mode=='direct':
        Q,V,D=jp.direct_path(qr,q,dq,T,n);return Q,V,D,[(0,n,T/(n-1))]
    if mode=='via':
        # Keep the original takeback waypoint; change terminal rate while
        # preserving the safe route towards contact. Both subpaths C2.
        S=max(.14/cap,.32*T);A=T-S
        Q1,V1,D1=jp.direct_path(qr,via,np.zeros(12),A,n)
        Q2,V2,D2=jp.direct_path(via,q,dq,S,n)
        return np.concatenate((Q1,Q2)),np.concatenate((V1,V2)),np.concatenate((D1,D2)),[(0,n,A/(n-1)),(n,2*n,S/(n-1))]
    S=cw.SWING_S/cap;A=T-S
    u=np.linspace(0,1,n)[:,None];q0=q-.5*S*dq;d=q0-qr
    h=10*u**3-15*u**4+6*u**5;hd=30*u**2-60*u**3+30*u**4;hdd=60*u-180*u**2+120*u**3
    Q=np.concatenate((qr+h*d,q0+.5*u*u*S*dq));V=np.concatenate((hd*d/A,u*dq));D=np.concatenate((hdd*d/A**2,np.broadcast_to(dq/S,(n,12))))
    return Q,V,D,[(0,n,A/(n-1)),(n,2*n,S/(n-1))]

def linear_bounds(qr,q,T,mode,cap,body,n=41,via=None):
    """Box constraints on terminal joint rate for the entire sampled path."""
    lo,hi,rates,trunk=ac.bounds(body);rates=rates*cap;acc=rates*cw.ACCEL_RATIO
    zero=np.zeros(12);Q,V,D,_=curve(qr,q,zero,T,mode,cap,n,via);Q1,V1,D1,_=curve(qr,q,np.ones(12),T,mode,cap,n,via)
    l=-rates.copy();u=rates.copy();tl=-trunk*cap;tu=trunk*cap
    def intersect(base,coef,low,high,L,U):
        for a,b in zip(base,coef):
            if abs(b)<1e-12:
                if np.any(a<low-1e-8) or np.any(a>high+1e-8):return None
            else:
                x=(low-a)/b;y=(high-a)/b;L=np.maximum(L,np.minimum(x,y));U=np.minimum(U,np.maximum(x,y))
        return L,U
    for base,coef,low,high in ((Q,(Q1-Q)[:,0],lo,hi),(V,(V1-V)[:,0],-rates,rates),(D,(D1-D)[:,0],-acc,acc)):
        out=intersect(base,coef,low,high,l,u)
        if out is None:return None
        l,u=out
    out=intersect(V[:,:2].sum(1),(V1-V)[:,0],-trunk*cap,trunk*cap,tl,tu)
    if out is None or np.any(l>u+1e-9) or out[0]>out[1]:return None
    return l,u,*out

def validate_samples(Q,V,D,groups,body,cap,nload,check_segments=True):
    lo,hi,rates,trunk=ac.bounds(body);rates=rates*cap
    if np.any(Q<lo-1e-7) or np.any(Q>hi+1e-7):return None,'range'
    if np.any(abs(V)>rates+1e-7) or np.max(abs(V[:,0]+V[:,1]))>trunk*cap+1e-7:return None,'rate'
    if np.any(abs(D)>rates*cw.ACCEL_RATIO+1e-7):return None,'acceleration'
    if check_segments:
        poses=[ac.pose(q,body,-1) for q in Q];head=np.array([p['head'] for p in poses])
        if head[:,2].min()<.04 or head[:,2].max()>body.height+body.overhead_clearance+.1:return None,'head_height'
        for start,end,dt in groups:
            if np.max(np.linalg.norm(np.diff(head[start:end],axis=0),axis=1))/dt>body.racket_max_speed*cap+1e-6:return None,'head_speed'
            for seg,limit in jp.SEGMENT_LIMITS.items():
                arr=np.array([p[seg][:2] for p in poses[start:end]])
                if np.max(np.linalg.norm(np.diff(arr,axis=0),axis=1))/dt>limit*cap+1e-6:return None,'segment_speed'
    clear=min(cw.clearance(q,body,-1) for q in Q)
    if clear<.004:return None,'collision'
    ix=np.unique(np.concatenate([np.linspace(start,end-1,nload).round().astype(int) for start,end,_ in groups]))
    load=max(np.max(abs(cw.generalized_load(Q[i],V[i],D[i],body,-1))/(cw.limits(body)*cap)) for i in ix)
    if load>1:return None,'load'
    return dict(clearance_m=float(clear),load_ratio=float(load)),'ok'

def fit_face(seed,normal,local,b):
    lo,hi,_,_=ac.bounds(b);target=local-cw.BALL_RADIUS*normal
    def residual(q):
        p=ac.pose(q,b,-1);return np.r_[p['head']-target,.35*(p['face']-normal),.012*(q-seed)]
    r=least_squares(residual,np.clip(seed,lo+1e-7,hi-1e-7),bounds=(lo,hi),max_nfev=90)
    p=ac.pose(r.x,b,-1)
    if np.linalg.norm(p['head']-target)>.008 or np.dot(p['face'],normal)<np.cos(np.deg2rad(3)) or cw.clearance(r.x,b,-1)<.004:return None
    return r.x

def rotations(n):
    # Alter loft and yaw around the already constrained terminal pose.
    for deg in (18,-18,35,-35):
        yield ac.ry(np.deg2rad(-deg))@n
    for deg in (18,-18):
        yield ac.rz(np.deg2rad(deg))@n

def solve_state(state,pr,templates,m,max_poses=7,max_attempts=180,max_solutions=1):
    b=pr.body;h=pr.handedness;r=state['receiver'];f=1-2*r;forward=np.array([f,f,1.]);reflect=np.array([1.,h,1.]);axial=np.array([h,1.,h])
    bs=np.asarray(state['ball']);pos=np.asarray(state['position']);vel=np.asarray(state['velocity']);fat=np.asarray(state['fatigue']);origin=np.asarray(state['origin']);imp=effective_fatigue(fat,pr.fatigue,np);cap=1-.25*imp[1]-.15*imp[2];body=effective_body(b,fat,pr.fatigue,np)
    local=racket.local_contact(pos,bs[:3],r,np);ref_local=local*reflect
    centers,faces,_,_,_,_,valid,fam=cm.profile(m,b,h,np);matched,kinds=cm.match(m,local,b,h,state['bounces'],np);windows=cm.readiness(m,b,h,origin,imp,np);i,_=cm.profile_index(m,b,np)
    mask=matched&valid&(windows<=state['window']+1e-5);indices=np.flatnonzero(mask)
    world=World();ball=world.ball;mass=ball.mass;I=mass*ball.radius**2*ball.inertia_ratio;torso=np.r_[vel,0.];vin=(bs[3:6]-torso)*forward*reflect;win=bs[6:9]*forward*axial
    global_targets=desired_velocities(bs,f,world);targets=(global_targets-torso)*forward*reflect;js=mass*(targets-vin)
    lo,hi,rates,trunk=ac.bounds(b);duration=cw.FOLLOW_S/cap;counts=Counter();solutions=[];extra=[]
    # Pose order: every existing contact first, then bounded face adjustments.
    jobs=[]
    for k in indices:
        row=templates[i][k];q=np.asarray(row['contact_q']);qr=np.asarray(row['ready_q']);dq=np.asarray(row['contact_qdot'])*cap;jobs.append((int(k),q,qr,dq,False))
    for k,q,qr,dq,_ in list(jobs):
        for normal in rotations(ac.pose(q,b,-1)['face']):extra.append((k,q,qr,dq,normal))
    for ix in range(len(jobs)+min(max_poses,len(extra))):
        if counts['attempt']>=max_attempts or len(solutions)>=max_solutions:break
        if ix<len(jobs):k,q,qr,prior,adjusted=jobs[ix]
        else:
            k,seed,qr,prior,n0=extra[ix-len(jobs)];q=fit_face(seed,n0,ref_local,b)
            if q is None:counts['ik_fail']+=1;continue
            adjusted=True
        counts['pose']+=1
        original_q=np.asarray(templates[i][k]['contact_q']);via=original_q-.5*cw.SWING_S/cap*prior
        pose_start=counts['attempt'];pose_budget=max(45,max_attempts//max(1,len(jobs)+min(max_poses,len(extra))))
        p=ac.pose(q,b,-1);n=p['face'];center=p['head']+ball.radius*n;delta=ref_local-center;tan=delta-(delta@n)*n
        if abs(delta@n)>cm.NORMAL_TOL or np.linalg.norm(tan)>cm.TANGENT_TOL:counts['patch_fail']+=1;continue
        M,Mi,J,A,g=cw.mobility(q,b);J=J+np.cross(A.T,tan).T;arm=-ball.radius*n;W=J@Mi@J.T+np.eye(3)/mass+(ball.radius**2/I)*(np.eye(3)-np.outer(n,n))
        normal=js@n;cone=(normal>0)&(np.linalg.norm(js-normal[:,None]*n,axis=1)<=body.racket_friction*normal+1e-7)
        omega=win+np.cross(np.broadcast_to(arm,js.shape),js)/I
        prop=np.concatenate((np.broadcast_to(bs[:3],global_targets.shape),global_targets,omega*forward*axial),axis=1)
        ids=np.flatnonzero(cone);ids=ids[batch_flight(prop[ids],world,f)] if len(ids) else ids
        counts['legal_proposals']+=len(ids)
        if not len(ids):continue
        vr=np.array([invert_sticking(vin,win,n,W,js[t],ball.radius,body.racket_restitution) for t in ids])
        kind=int(kinds[k]);lim=body.racket_max_speed*pr.strokes.racket_speed_fraction[kind]
        good=(np.linalg.norm(vr,axis=1)<=lim)&strike_zone.height_eligible(bs[2],body,kind,np);ids=ids[good];vr=vr[good]
        if not len(ids):continue
        recoil=js[ids]@J@Mi.T
        # Rank by minimum-norm required rate, recoil and similarity to existing pose.
        dq_guess=vr@np.linalg.pinv(J).T
        score=np.linalg.norm(dq_guess/(rates*cap),axis=1)+.45*np.linalg.norm((dq_guess-recoil)/(rates*cap),axis=1)
        order=np.argsort(score)[:36];ids=ids[order];vr=vr[order];recoil=recoil[order]
        limit=min(state['window'],1.2/cap);times=sorted(set(round(float(t),5) for t in (limit,.85*limit,.7*limit,.55*limit,.4*limit) if t>=.14),reverse=True)
        plans=[]
        for T in times:
            for mode in ('via','direct','staged'):
                if mode!='direct' and T<=cw.SWING_S/cap+.04:continue
                bb=linear_bounds(qr,q,T,mode,cap,b,via=via)
                if bb is not None:plans.append((T,mode,bb))
        if not plans:counts['no_path_bounds']+=1;continue
        for target,req,rec in zip(ids,vr,recoil):
            for T,mode,(l,u,tl,tu) in plans:
                if counts['attempt']>=max_attempts or counts['attempt']-pose_start>=pose_budget or len(solutions)>=max_solutions:break
                # Post-impact monotone stopping path and speed/accel bounds.
                postlim=np.minimum(rates*cap,rates*cw.ACCEL_RATIO*cap*duration)
                low=np.maximum(l,rec+np.maximum(-postlim,2*(lo-q)/duration));high=np.minimum(u,rec+np.minimum(postlim,2*(hi-q)/duration))
                low_sum=max(tl,rec[0]+rec[1]-trunk*cap);high_sum=min(tu,rec[0]+rec[1]+trunk*cap)
                if np.any(high-low<1e-8) or low_sum>high_sum:counts['bounds_reject']+=1;continue
                counts['attempt']+=1
                # Regularized, bounded inverse Jacobian; choose a balanced pre/post rate.
                ref=.5*rec if mode=='via' else .65*prior+.35*.5*rec
                Aeq=np.vstack((J,.018*np.diag(1/(rates*cap))));rhs=np.r_[req,.018*ref/(rates*cap)]
                result=lsq_linear(Aeq,rhs,bounds=(low,high),max_iter=40,lsmr_tol='auto');dq=result.x
                if np.linalg.norm(J@dq-req)>.06 or not low_sum-1e-6<=dq[0]+dq[1]<=high_sum+1e-6:counts['rate_infeasible']+=1;continue
                slip=J@dq-(vin+np.cross(win,arm));j,ok=ji.impulse_solve(slip,n,W,body.racket_restitution,body.racket_friction,np)
                vo=vin+j/mass;wo=win+np.cross(arm,j)/I;after=dq-Mi@J.T@j
                E0=.5*mass*vin@vin+.5*I*win@win+.5*dq@M@dq;E1=.5*mass*vo@vo+.5*I*wo@wo+.5*after@M@after
                if not ok or E1>E0+1e-4 or np.linalg.norm(J@dq)>lim+1e-5 or vo[0]+torso[0]*f<=0 or np.any(abs(M@(-after/duration)+g)>cw.limits(b)*cap):counts['impact_reject']+=1;continue
                launch=np.r_[bs[:3],vo*forward*reflect+torso,wo*forward*axial]
                counts['impact_candidate']+=1
                def check(n,nload):
                    Q,V,D,groups=curve(qr,q,dq,T,mode,cap,n,via)
                    pre,why=validate_samples(Q,V,D,groups,b,cap,nload)
                    if pre is None:return None,'pre_'+why
                    u=np.linspace(0,1,n)[:,None];Q=q+(u-.5*u*u)*duration*after;V=(1-u)*after;D=np.broadcast_to(-after/duration,Q.shape)
                    post,why=validate_samples(Q,V,D,[(0,n,duration/(n-1))],b,cap,nload,False)
                    if post is None:return None,'post_'+why
                    return (pre,post),'ok'
                checked,why=check(41,9)
                if checked is None:counts[why]+=1;continue
                fl=flight(launch,world.ball,world.air,world.court)
                if fl.event!=Event.GROUND or not in_bounds(fl.state[:3],f,world.court,np):counts['actual_out']+=1;continue
                checked,why=check(241,41)
                if checked is None:counts['dense_'+why]+=1;continue
                pre,post=checked
                sol=dict(template=k,kind=kind,adjusted_face=adjusted,q=q.tolist(),ready_q=qr.tolist(),dq=dq.tolist(),dq_after=after.tolist(),face=n.tolist(),contact_center=center.tolist(),duration=T,mode=mode,via=via.tolist(),capacity=float(cap),launch=launch.tolist(),landing=np.asarray(fl.state[:3]).tolist(),pre=pre,post=post,energy_delta_j=float(E1-E0),racket_speed_mps=float(np.linalg.norm(J@dq)),racket_cap_mps=float(lim),target_velocity_error_mps=float(np.linalg.norm(vo-targets[target])),impulse=j.tolist(),racket_velocity=(J@dq).tolist())
                solutions.append(sol);counts['success']+=1
                if len(solutions)>=max_solutions:break
            if counts['attempt']>=max_attempts or counts['attempt']-pose_start>=pose_budget or len(solutions)>=max_solutions:break
    return dict(state=state,solutions=solutions,counts=dict(counts))
