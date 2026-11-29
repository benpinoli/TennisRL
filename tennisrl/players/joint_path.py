"""Offline articulated audit of an actual terminal racket swing.

The swing is not re-optimized to achieve a desired shot. Reconstruct the
existing head arc and its time profile, then search a family of continuous
torso rotations and two-link dominant-arm poses. This is a reduced-order
kinematic diagnostic, not multibody dynamics or a validated human joint model.
"""
import numpy as np


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def angle(a,b):
    return np.arccos(np.clip(np.sum(unit(a)*unit(b),axis=-1),-1.,1.))


def trajectory(contact,relative_velocity,body,impairment,length,speed_fraction,hand_sign,face_local,window,yaw_end,samples=41,spin_kind=0,variant=1):
    contact=np.asarray(contact,float);relative_velocity=np.asarray(relative_velocity,float);f=np.asarray(impairment,float)
    speed=np.linalg.norm(relative_velocity);length=float(length)
    if length<1e-7 or speed<1e-7:return {'status':'compact_or_static','samples':0}
    direction=unit(relative_velocity);arm=max(.2,(body.wingspan-body.shoulder_width)/2)+body.racket_reach
    z=np.clip(contact[2],body.height*body.crouch_shoulder_fraction,body.height*body.shoulder_height_fraction+body.jump_height)
    shoulder0=np.array([0.,hand_sign*body.shoulder_width/2,z]);inward=shoulder0-contact;inward-=np.dot(inward,direction)*direction
    if np.linalg.norm(inward)<1e-7:inward=np.cross(direction,[0.,0.,1.])
    if np.linalg.norm(inward)<1e-7:inward=np.array([0.,1.,0.])
    inward=unit(inward);radius=.85*arm
    a=body.racket_acceleration*(1-.26*f[1]-.12*f[2]);brake=body.racket_braking*(1-.20*f[1]-.10*f[2]);top=min(body.racket_max_speed*speed_fraction*(1-.22*f[1]-.10*f[2]),np.sqrt(body.racket_radial_acceleration*radius*(1-.22*f[1]-.10*f[2])))
    peak=max(speed,min(top,np.sqrt(max(0.,(2*length+speed**2/brake)/(1/a+1/brake)))))
    ramp=peak/a;decel=(peak-speed)/brake;cruise=max(0.,length-.5*peak*ramp-.5*(peak+speed)*decel)/max(peak,1e-8);duration=ramp+cruise+decel
    t=np.linspace(0.,duration,samples);distance=np.where(t<=ramp,.5*a*t*t,np.where(t<=ramp+cruise,.5*peak*ramp+peak*(t-ramp),length-speed*(duration-t)-.5*brake*(duration-t)**2))
    theta=(length-distance)/radius;head=contact-radius*np.sin(theta)[:,None]*direction+radius*(1-np.cos(theta))[:,None]*inward
    normal=unit(np.asarray(face_local,float));yaw_face=np.arctan2(normal[1],normal[0]);pitch_face=np.arctan2(normal[2],np.linalg.norm(normal[:2]));fraction=np.clip((window-duration+t)/max(window,1e-8),0.,1.)
    fy=yaw_face*fraction;fp=pitch_face*fraction;face=np.stack((np.cos(fp)*np.cos(fy),np.cos(fp)*np.sin(fy),np.sin(fp)),axis=-1)
    # Body yaw can plausibly move during the terminal segment; search a
    # finite, symmetric set of starting yaw angles ending at the actual pose.
    bound=.55 if spin_kind in (2,3,5,6,8) else 1.10
    starts=np.unique(np.clip(yaw_end+np.linspace(-1.,1.,9)*4.5*duration,-bound,bound));l1=.48*max(.2,(body.wingspan-body.shoulder_width)/2)*(1+body.arm_asymmetry);l2=.52*max(.2,(body.wingspan-body.shoulder_width)/2)*(1+body.arm_asymmetry)
    dt=t[1]-t[0];best=None
    end_yaws=[yaw_end] if variant==1 else np.unique(np.clip([yaw_end,-.55,0.,.55],-bound,bound))
    twist_ends=[0.] if variant==1 else [-.65,0.,.65]
    poles=[[0.,hand_sign,-.45]] if variant==1 else [[0.,hand_sign,-.45],[-1.,0.,0.],[0.,0.,-1.],[1.,0.,0.],[0.,hand_sign,1.]]
    for ye in end_yaws:
      initial_yaws=starts if variant==1 else np.unique(np.clip(ye+np.linspace(-1.,1.,5)*4.5*duration,-bound,bound))
      for yaw0 in initial_yaws:
        yaw=np.linspace(yaw0,ye,samples);shoulder=np.stack((-hand_sign*body.shoulder_width/2*np.sin(yaw),hand_sign*body.shoulder_width/2*np.cos(yaw),np.full(samples,z)),axis=-1)
        delta=head-shoulder;projected=delta-np.sum(delta*face,axis=-1,keepdims=True)*face
        base=unit(projected);ortho=np.cross(face,base)
        for twist0 in (-.65,0.,.65):
          for twist_end in twist_ends:
            twist=np.linspace(twist0,twist_end,samples);shaft=base*np.cos(twist)[:,None]+ortho*np.sin(twist)[:,None]
            wrist=head-body.racket_reach*shaft;d=wrist-shoulder;distance=np.linalg.norm(d,axis=-1);axis=unit(d)
            along=(l1*l1-l2*l2+distance**2)/(2*np.maximum(distance,1e-9));height=np.sqrt(np.maximum(0.,l1*l1-along*along))
            for pole in poles:
                pole=np.asarray(pole,float);perp=unit(pole-np.sum(pole*axis,axis=-1,keepdims=True)*axis)
                elbow=shoulder+along[:,None]*axis+height[:,None]*perp
                upper=elbow-shoulder;forearm=wrist-elbow;elbow_angle=angle(-upper,forearm)
                link_error=max(np.max(np.abs(np.linalg.norm(upper,axis=-1)-l1)),np.max(np.abs(np.linalg.norm(forearm,axis=-1)-l2)))
                geometric=bool(np.all((distance>=abs(l1-l2))&(distance<=l1+l2)) and np.min(elbow_angle)>=np.deg2rad(25)-1e-6 and np.max(elbow_angle)<=np.deg2rad(175)+1e-6 and link_error<1e-5 and np.max(abs(np.sum(shaft*face,axis=-1)))<1e-5)
                speeds={'torso':float(np.max(np.abs(np.diff(yaw)))/dt),'upper_arm':float(np.max(angle(upper[1:],upper[:-1]))/dt),'elbow':float(np.max(np.abs(np.diff(elbow_angle)))/dt),'wrist_relative':float(np.max(np.abs(np.diff(angle(forearm,shaft))))/dt),'racket_shaft':float(np.max(angle(shaft[1:],shaft[:-1]))/dt),'face':float(np.max(angle(face[1:],face[:-1]))/dt)}
                score=(not geometric, max(speeds.values()),link_error)
                if best is None or score<best[0]:
                    best=(score,dict(status='audited',samples=samples,duration_s=float(duration),geometric_feasible=geometric,link_error_m=float(link_error),head_endpoint_error_m=float(np.linalg.norm(head[-1]-contact)),peak_rate_rad_s=speeds,elbow_min_deg=float(np.rad2deg(elbow_angle.min())),elbow_max_deg=float(np.rad2deg(elbow_angle.max())),rate_sensitivity={str(k):bool(geometric and speeds['torso']<=4.5+1e-6 and all(speeds[j]<=k for j in ('upper_arm','elbow','wrist_relative','racket_shaft'))) for k in (15,25,35)},path={'time_s':t.tolist(),'head_m':head.tolist(),'shoulder_m':shoulder.tolist(),'elbow_m':elbow.tolist(),'wrist_m':wrist.tolist(),'face_normal':face.tolist(),'torso_yaw_rad':yaw.tolist(),'elbow_angle_rad':elbow_angle.tolist(),'wrist_angle_rad':angle(forearm,shaft).tolist()}))
    return best[1]
