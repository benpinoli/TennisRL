"""Research forward kinematic chain; not yet the rally transition.

A single dominant arm, independent pelvis/thorax rotations and pelvis
height. Joint positions and velocities are explicit. Forward kinematics
produce the racket shaft, face, and contact-point velocity via a Jacobian.
"""
import numpy as np
from scipy.optimize import least_squares,lsq_linear,minimize
from scipy.stats import qmc

NAMES=('pelvis_yaw','thorax_relative_yaw','thorax_pitch','thorax_roll','pelvis_height','shoulder_azimuth','shoulder_elevation','shoulder_internal_rotation','elbow_flexion','forearm_pronation','wrist_flexion','wrist_deviation')

def rx(a):
    c,s=np.cos(a),np.sin(a);return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def ry(a):
    c,s=np.cos(a),np.sin(a);return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def rz(a):
    c,s=np.cos(a),np.sin(a);return np.array([[c,-s,0],[s,c,0],[0,0,1]])

def bounds(body):
    h=body.height
    lo=np.array([-1.1,-.65,-.40,-.40,.38*h,-np.pi,-1.55,-np.pi,np.deg2rad(5),-1.6,-1.4,-.9])
    hi=np.array([1.1,.65,.40,.40,.60*h+body.jump_height,np.pi,1.55,np.pi,np.deg2rad(155),1.6,1.4,.9])
    # Comparable measured mean + 2 SD, not categorical physiological caps.
    measured=np.deg2rad([540.5+2*40.5,745+2*82.1,793.7+2*83.,277.5+2*95.9])
    rates=np.array([measured[0],8.,6.,6.,2.5,18.,15.,measured[2],measured[3],15.,12.,12.])
    return lo,hi,rates,measured[1]

def pose(q,body,hand):
    q=np.asarray(q);pelvis=np.array([0.,0.,q[4]])
    thorax=rz(q[0]+q[1])@ry(q[2])@rx(q[3]);shoulder=pelvis+thorax@np.array([0.,hand*body.shoulder_width/2,(body.shoulder_height_fraction-.53)*body.height])
    arm=max(.2,(body.wingspan-body.shoulder_width)/2)*(1+body.arm_asymmetry)
    upper=thorax@rz(q[5])@ry(q[6])@rx(q[7]);elbow=shoulder+upper@np.array([.48*arm,0.,0.]);forearm=upper@rz(hand*q[8]);wrist=elbow+forearm@np.array([.52*arm,0.,0.]);frame=forearm@rx(q[9])@ry(q[10])@rz(q[11]);head=wrist+frame@np.array([body.racket_reach,0.,0.]);face=frame[:,2]
    return dict(pelvis=pelvis,shoulder=shoulder,elbow=elbow,wrist=wrist,head=head,face=face)

def jacobian(q,body,hand,eps=1e-5,segment="head"):
    columns=[]
    for j in range(len(q)):
        delta=np.zeros(len(q));delta[j]=eps
        columns.append((pose(q+delta,body,hand)[segment]-pose(q-delta,body,hand)[segment])/(2*eps))
    return np.column_stack(columns)

def fit_contact(contact,face,velocity,body,hand,origin,impairment,window,duration=.12,starts=12,segment_bounds=False,validator=None,use_legacy_time=True):
    from .racket import compact_time
    contact=np.asarray(contact);face=np.asarray(face);velocity=np.asarray(velocity);lo,hi,rates,trunk_rate=bounds(body)
    center=(lo+hi)/2;center[5]=hand*.85;center[8]=.8;center[10]=-.65
    # Deterministic quasi-random multistart of the inverse pose solver;
    # no weights or policy probabilities are changed.
    points=qmc.Halton(len(lo),scramble=False).random(starts)[1:]
    guesses=[np.clip(center,lo+1e-6,hi-1e-6),*(lo+(hi-lo)*(.05+.9*points))]
    segment_limits={"shoulder":3.8,"elbow":7.5,"wrist":12.6}
    best=None
    for guess in guesses:
        def residual(q):
            p=pose(q,body,hand);return np.r_[p['head']-contact,.35*(p['face']-face),.0005*(q-center)]
        fit=least_squares(residual,guess,bounds=(lo,hi),max_nfev=160,ftol=1e-8,xtol=1e-8,gtol=1e-8);q=fit.x;p=pose(q,body,hand)
        error=float(np.linalg.norm(p['head']-contact));face_error=float(np.rad2deg(np.arccos(np.clip(np.dot(p['face'],face),-1.,1.))))
        J=jacobian(q,body,hand)
        # q(t)=q0+0.5*(terminal velocity/T)*t^2, from rest to contact.
        # Bound both endpoints, hence the entire monotone segment.
        v_lo=np.maximum(-rates,2*(q-hi)/duration);v_hi=np.minimum(rates,2*(q-lo)/duration)
        dq=lsq_linear(J,velocity,bounds=(v_lo-1e-10,v_hi+1e-10),lsmr_tol='auto').x
        if segment_bounds or abs(dq[0]+dq[1])>trunk_rate:
            segment_j={k:jacobian(q,body,hand,segment=k)[:2] for k in segment_limits} if segment_bounds else {}
            def inequality(v):
                return np.array([trunk_rate-v[0]-v[1],trunk_rate+v[0]+v[1],*[limit**2-np.dot(segment_j[k]@v,segment_j[k]@v) for k,limit in segment_limits.items() if k in segment_j]])
            con={'type':'ineq','fun':inequality}
            opt=minimize(lambda v:np.sum((J@v-velocity)**2)+1e-9*np.sum(v*v),dq,bounds=list(zip(v_lo,v_hi)),constraints=[con],method='SLSQP',options={'maxiter':100,'ftol':1e-10});dq=opt.x
        speed_error=float(np.linalg.norm(J@dq-velocity));q0=q-.5*dq*duration
        transfer=float(compact_time(np.asarray(origin),pose(q0,body,hand)['head'],body,impairment,np));time_ok=(not use_legacy_time) or transfer+duration<=window+1e-6
        t=np.linspace(0.,duration,41);qs=q0+.5*(t[:,None]**2/duration)*dq;qd=t[:,None]/duration*dq;path=[pose(qq,body,hand) for qq in qs];head=np.stack([pp['head'] for pp in path]);range_ok=bool(np.all(qs>=lo-1e-7) and np.all(qs<=hi+1e-7) and np.all(abs(qd)<=rates+1e-7) and np.max(abs(qd[:,0]+qd[:,1]))<=trunk_rate+1e-7 and np.all(head[:,2]>=.04) and np.all(head[:,2]<=body.height+body.overhead_clearance+.1))
        horizontal={key:float(np.max(np.linalg.norm(np.diff(np.stack([pp[key][:2] for pp in path]),axis=0),axis=-1)/(t[1]-t[0]))) for key in segment_limits}
        if segment_bounds:
            range_ok=range_ok and all(horizontal[k]<=v+1e-5 and np.linalg.norm(segment_j[k]@dq)<=v+1e-5 for k,v in segment_limits.items())
        passed=error<=.02 and face_error<=5 and speed_error<=.5 and time_ok and range_ok
        score=(not passed,error/.02+face_error/5+speed_error/.5+max(0.,transfer+duration-window)/.05+int(not range_ok)*10)
        if validator is not None or best is None or score<best[0]:
            linear={key:float(np.max(np.linalg.norm(np.diff(np.stack([pp[key] for pp in path]),axis=0),axis=-1)/(t[1]-t[0]))) for key in ('shoulder','elbow','wrist','head')}
            face_speed=float(np.max(np.arccos(np.clip(np.sum(np.stack([pp['face'] for pp in path[:-1]])*np.stack([pp['face'] for pp in path[1:]]),axis=-1),-1.,1.)))/(t[1]-t[0]))
            candidate=dict(passed=bool(passed),position_error_m=error,face_error_deg=face_error,velocity_error_mps=speed_error,transfer_s=transfer,duration_s=duration,window_s=float(window),time_ok=bool(time_ok),range_ok=range_ok,desired_speed_mps=float(np.linalg.norm(velocity)),achieved_speed_mps=float(np.linalg.norm(J@dq)),terminal_velocity_vector_mps=(J@dq).tolist(),peak_segment_linear_speed_mps=linear,peak_segment_horizontal_speed_mps=horizontal,segment_speed_limits=segment_limits if segment_bounds else {},peak_face_rate_rad_s=face_speed,terminal_joint_acceleration=(dq/duration).tolist(),joint_names=NAMES,contact_q=q.tolist(),contact_qdot=dq.tolist(),rate_limits=rates.tolist(),trunk_rate_limit=float(trunk_rate),path={'t_s':t.tolist(),'q':qs.tolist(),'qdot':qd.tolist(),**{key:[pp[key].tolist() for pp in path] for key in path[0]}})
            if validator is not None and passed:
                validation=validator(candidate)
                candidate['validation']=validation
                passed=bool(validation['passed'])
                candidate['passed']=passed
                score=(not passed,score[1]+(0 if passed else 100))
            if best is None or score<best[0]:best=(score,candidate)
        if passed:break
    return best[1]
