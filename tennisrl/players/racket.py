"""Functional racket-head reachability and dissipative oblique impact.

A decision at contact describes a feasible preceding swing, not a command
to move a racket instantaneously. The carried origin is the body-relative
racket head at the start of available preparation. Endpoints at takeback
are rest-to-rest; the final segment may accelerate into impact. This is a
bounded kinematic approximation, not a full musculoskeletal simulation.
"""
from typing import NamedTuple
import numpy as np
from . import preparation as prep_study


class Impact(NamedTuple):
    launch: object
    racket_velocity: object
    required_racket_velocity: object
    face_normal: object
    impulse: object
    speed_limit: object
    preparation_required: object
    swing_length: object
    feasible: object
    limited: object
    followthrough: object
    braking_time: object


def norm(x,xp):
    return xp.linalg.norm(x,axis=-1)


def ready_pose(body,xp=np):
    return xp.stack((.34*body.height/1.83,0.*body.height,.93*body.height),axis=-1)


def local_contact(position,ball_xyz,hitter,xp=np):
    f=1-2*hitter
    return xp.concatenate(((ball_xyz[:2]-position)*f,ball_xyz[2:3]))


def rest_time(distance,acceleration,speed,xp=np):
    """Time under a symmetric rest-to-rest acceleration/speed limit."""
    a=xp.maximum(acceleration,1e-6);v=xp.maximum(speed,1e-6)
    return xp.where(distance<=v*v/a,2*xp.sqrt(xp.maximum(distance,0.)/a),distance/v+v/a)


def prepare_limits(body,fatigue,xp=np):
    upper,coord=fatigue[1],fatigue[2]
    return (body.racket_prepare_acceleration*(1-.25*upper-.15*coord),
            body.racket_prepare_speed*(1-.18*upper-.12*coord))


def transfer_distance(origin,destination,body,xp=np):
    """Shortest conservative path around the front of the torso cylinder.

    Both head positions are body-relative. When the straight XY segment
    passes through the central torso envelope, use a front/side waypoint.
    This approximates the takeback path but never treats side reversal as
    a zero-distance racket move.
    """
    delta=destination-origin;xy=delta[..., :2];o=origin[..., :2]
    fraction=xp.clip(-xp.sum(o*xy,axis=-1)/xp.maximum(xp.sum(xy*xy,axis=-1),1e-9),0.,1.)
    closest=o+xy*fraction[...,None]
    border=.5*body.shoulder_width+.12
    obstructed=(norm(closest,xp)<border)&(norm(o,xp)>border)&(norm(destination[..., :2],xp)>border)
    sign=xp.where(destination[...,1]>=0,1.,-1.)
    z=xp.broadcast_to(.5*(origin[...,2]+destination[...,2]),sign.shape)
    via=xp.stack((xp.full_like(sign,border+.15),sign*(border+.15),z),axis=-1)
    direct=norm(delta,xp);detour=norm(via-origin,xp)+norm(destination-via,xp)
    return xp.where(obstructed,detour,direct)


def compact_time(origin,contact,body,fatigue,xp=np):
    a,v=prepare_limits(body,fatigue,xp)
    return rest_time(transfer_distance(origin,contact,body,xp),a,v,xp)


def stroke_body(body,kind,xp=np):
    """Compact hands can transfer and settle faster; no teleportation."""
    compact=(kind==2)|(kind==3)|(kind==5)|(kind==6)|(kind==8)
    boost=xp.where(compact,1.35,1.)
    return body._replace(racket_prepare_acceleration=body.racket_prepare_acceleration*boost,
                         racket_prepare_speed=body.racket_prepare_speed*xp.sqrt(boost),
                         racket_braking=body.racket_braking*xp.where(compact,1.20,1.))


def stroke_ready_time(origin,contact,body,impairment,table,kind,xp=np,handedness=1):
    """Use E9b total time once, not an extra delay atop the entire swing.

    Correct the neutral-ready reference by the modeled actual origin transfer
    and profile setup/fatigue. Original necessary transfer still bounds it.
    The existing impact solver separately checks the actual feasible swing.
    """
    setup=table.preparation[kind]*(1+.3*impairment[1]+.3*impairment[2])
    sb=stroke_body(body,kind,xp)
    transfer=compact_time(origin,contact,sb,impairment,xp)
    neutral=compact_time(ready_pose(body,xp),contact,sb,xp.zeros_like(impairment),xp)
    reference,reference_setup=prep_study.reference_time(contact[2],body,kind,-handedness*contact[1]<0,xp)
    return xp.maximum(setup+transfer,reference-reference_setup+setup+transfer-neutral)


def face_orientation(normal,hitter,window,kind,xp=np):
    """Finite angular reorientation from a forward-ready face, yaw/pitch bounds.

    This is a reduced-order wrist/forearm envelope, not an articulated
    wrist trajectory. Angle limits and rate are synthetic priors.
    """
    f=1-2*hitter;local=normal*xp.asarray([f,f,1.],dtype=normal.dtype)
    yaw=xp.arctan2(local[1],local[0]);pitch=xp.arctan2(local[2],xp.linalg.norm(local[:2]))
    omega=xp.where((kind==5)|(kind==6),12.,10.)
    yaw=xp.clip(yaw,-1.12,1.12);pitch=xp.clip(pitch,-1.15,1.00)
    scale=xp.minimum(1.,omega*xp.maximum(window,0.)/xp.maximum(xp.sqrt(yaw*yaw+pitch*pitch),1e-8))
    yaw=yaw*scale;pitch=pitch*scale
    return xp.stack((xp.cos(pitch)*xp.cos(yaw)*f,xp.cos(pitch)*xp.sin(yaw)*f,xp.sin(pitch)))


def joint_geometry(contact,normal,body,window,kind,hand_sign,hitter,xp=np):
    """Search feasible torso yaw + two-link arm and racket-plane geometry.

    Shoulder yaw is bounded by time and stroke. The wrist/handle lies one
    racket length from the head in the string plane. The two arm links
    determine elbow angle by the cosine rule. This is an IK envelope only.
    """
    f=1-2*hitter;n=normal*xp.asarray([f,f,1.],dtype=normal.dtype)
    compact=(kind==2)|(kind==3)|(kind==5)|(kind==6)|(kind==8)
    bound=xp.minimum(xp.where(compact,.55,1.10),4.5*xp.maximum(window,0.))
    yaw=bound*xp.asarray([-1.,-.5,0.,.5,1.],dtype=contact.dtype)
    shoulder_z=xp.clip(contact[2],body.height*body.crouch_shoulder_fraction,body.height*body.shoulder_height_fraction+body.jump_height)
    # A shoulder can turn forward or back with torso yaw.
    shoulder=xp.stack((-hand_sign*body.shoulder_width/2*xp.sin(yaw),hand_sign*body.shoulder_width/2*xp.cos(yaw),xp.full_like(yaw,shoulder_z)),axis=-1)
    delta=contact-shoulder;dplane=delta-xp.sum(delta*n,axis=-1,keepdims=True)*n
    shaft=dplane/xp.maximum(norm(dplane,xp)[:,None],1e-8)
    handle=contact-body.racket_reach*shaft
    distance=norm(handle-shoulder,xp)
    arm=xp.maximum(.2,(body.wingspan-body.shoulder_width)/2)*(1+body.arm_asymmetry)
    l1=.48*arm;l2=.52*arm
    # elbow internal angle 25–175 degrees; a few cm effective grip/shoulder
    # compliance accounts for the simplified anatomical endpoints.
    lo=xp.sqrt(l1*l1+l2*l2-2*l1*l2*xp.cos(.4363));hi=xp.sqrt(l1*l1+l2*l2-2*l1*l2*xp.cos(3.054))+.04
    error=xp.maximum(lo-distance,0.)+xp.maximum(distance-hi,0.)
    index=xp.argmin(error+.002*xp.abs(yaw))
    elbow=xp.arccos(xp.clip((l1*l1+l2*l2-distance[index]**2)/(2*l1*l2),-1.,1.))
    return error[index]<=1e-5,yaw[index],elbow


def recover(origin,body,fatigue,available,xp=np):
    """Rest-to-rest time-optimal straight segment toward the ready pose."""
    dest=ready_pose(body,xp);delta=dest-origin;d=norm(delta,xp)
    a,v=prepare_limits(body,fatigue,xp)
    peak=xp.minimum(v,xp.sqrt(xp.maximum(0.,a*d)));ramp=peak/xp.maximum(a,1e-6)
    cruise=xp.maximum(0.,(d-peak*peak/a)/xp.maximum(peak,1e-6))
    total=2*ramp+cruise;t=xp.clip(available,0.,total)
    remaining=total-t
    progress=xp.where(t<=ramp,.5*a*t*t,xp.where(t<=ramp+cruise,.5*a*ramp*ramp+peak*(t-ramp),d-.5*a*remaining*remaining))
    alpha=xp.clip(progress/xp.maximum(d,1e-6),0.,1.)
    return origin+delta*alpha


def height_spin_factor(contact_z,body,ball_radius=.0335,xp=np):
    """Upward swing/follow-through clearance, with a low-ball clearance limit.

    The height curve is a provisional geometric capability prior, not a
    reward and not a claim that every high contact must be flat.
    """
    top=body.height+body.overhead_clearance
    high=xp.clip((top-contact_z)/(.69*body.height),.10,1.)
    low=xp.clip((contact_z-ball_radius)/(.35*body.height),.15,1.)
    return xp.minimum(high,low)


def swing_capacity(origin,contact,direction,body,fatigue,window,length_fraction,speed_fraction,hand_sign,xp=np,requested_speed=1e6):
    """Search bounded curved terminal swing paths behind the contact point.

    Each candidate has a real geometric takeback endpoint, sufficient
    rest-to-rest travel time, and an acceleration-limited forward segment.
    Maximal terminal speed is bounded by both elapsed time and path length.
    The path starts/ends inside an arm+racket sphere around the active
    shoulder; the contact shell independently enforces the real strike side.
    """
    # Compact block (zero terminal swing) plus progressively longer segments.
    fractions=xp.asarray([0.,.18,.35,.52,.70,.85,1.],dtype=contact.dtype)
    length=fractions*length_fraction*body.height/1.83
    arm=xp.maximum(.2,(body.wingspan-body.shoulder_width)/2)+body.racket_reach
    # The shoulder can crouch or elevate/incline; approximate its height at
    # the contact and use the same shoulder for the two swing endpoints.
    shoulder_z=xp.clip(contact[2],body.height*body.crouch_shoulder_fraction,
                       body.height*body.shoulder_height_fraction+body.jump_height)
    shoulder=xp.stack((0.*shoulder_z,hand_sign*body.shoulder_width/2,shoulder_z))
    radius=arm*1.04
    # Curvature toward the shoulder represents a rotational swing, rather
    # than demanding a physically implausible straight racket backswing.
    inward=shoulder-contact;inward=inward-xp.sum(inward*direction)*direction
    fallback=xp.cross(direction,xp.asarray([0.,0.,1.],dtype=contact.dtype))
    fallback=xp.where(norm(fallback,xp)>1e-6,fallback,xp.asarray([0.,1.,0.],dtype=contact.dtype))
    inward=xp.where(norm(inward,xp)>1e-6,inward,fallback)
    inward=inward/xp.maximum(norm(inward,xp),1e-6)
    arc_radius=.85*arm
    theta=length/arc_radius
    def point(angle):
        return contact[None,:]-arc_radius*xp.sin(angle)[:,None]*direction[None,:]+arc_radius*(1-xp.cos(angle))[:,None]*inward[None,:]
    waypoints=point(theta);midpoint=point(theta/2.)
    def inside(p):
        return (norm(p-shoulder[None,:],xp)<=radius)&(p[:,2]>=.04)&(p[:,2]<=body.height+body.overhead_clearance)
    reachable=inside(waypoints)&inside(midpoint)
    contact_ok=norm(contact-shoulder,xp)<=radius
    pa,pv=prepare_limits(body,fatigue,xp)
    travel=rest_time(transfer_distance(origin[None,:],waypoints,body,xp),pa,pv,xp)
    upper,coord=fatigue[1],fatigue[2]
    a=body.racket_acceleration*(1-.26*upper-.12*coord)
    top_speed=body.racket_max_speed*speed_fraction*(1-.22*upper-.10*coord)
    top_speed=xp.minimum(top_speed,xp.sqrt(body.racket_radial_acceleration*arc_radius*(1-.22*upper-.10*coord)))
    remain=xp.maximum(0.,window-travel)
    terminal=xp.minimum(requested_speed,xp.minimum(top_speed,xp.minimum(xp.sqrt(2*a*length),a*remain)))
    # Bound vertical terminal speed by the distance available to brake
    # before the upper/lower head envelope or court surface is reached.
    braking=body.racket_braking*(1-.20*upper-.10*coord)
    vertical=xp.where(direction[2]>=0,body.height+body.overhead_clearance-contact[2],contact[2]-.04)
    vertical_limit=xp.sqrt(2*braking*xp.maximum(0.,vertical))/xp.maximum(xp.abs(direction[2]),1e-6)
    terminal=xp.minimum(terminal,vertical_limit)
    # Verify that a path ending at this (possibly reduced) speed can be
    # traversed from rest. Accelerate to a peak, optionally cruise, brake
    # to the requested terminal speed. A lower endpoint speed is not free.
    peak=xp.minimum(top_speed,xp.sqrt(xp.maximum(0.,(2*length+terminal**2/braking)/(1/a+1/braking))))
    peak=xp.maximum(peak,terminal)
    ramp=peak/a;decel=(peak-terminal)/braking
    cruise=xp.maximum(0.,length-.5*peak*ramp-.5*(peak+terminal)*decel)/xp.maximum(peak,1e-6)
    min_swing=ramp+decel+cruise
    feasible=reachable&contact_ok&(window>=travel+min_swing-1e-5)
    terminal=xp.where(feasible,terminal,-1.)
    i=xp.argmax(terminal)
    return xp.maximum(0.,terminal[i]),travel[i],length[i],xp.any(feasible)


def oblique_collision(velocity,omega,racket_velocity,face_normal,ball,body,xp=np):
    """Passive normal restitution and Coulomb-limited tangential impulse.

    The effective racket head recoils. Both ball translation and spin derive
    from the same impulse; no independent clipping of the resulting spin.
    """
    mass=ball.mass; inertia=mass*ball.radius**2*ball.inertia_ratio
    r=-ball.radius*face_normal
    surface=velocity+xp.cross(omega,r)
    slip=racket_velocity-surface
    normal_slip=xp.sum(slip*face_normal)
    M=body.racket_effective_mass
    inv_n=1/mass+1/M
    jn=xp.maximum(0.,(1+body.racket_restitution)*normal_slip/inv_n)
    jt=(slip-normal_slip*face_normal)/(inv_n+ball.radius**2/inertia)
    jt=jt*xp.minimum(1.,body.racket_friction*jn/xp.maximum(norm(jt,xp),1e-9))
    impulse=jn*face_normal+jt
    return velocity+impulse/mass,omega+xp.cross(r,impulse)/inertia,impulse


def followthrough(contact,actual,impulse,body_velocity,body,fatigue,hitter,hand_sign,xp=np):
    sign=xp.asarray([1-2*hitter,1-2*hitter,1.],dtype=actual.dtype)
    torso=xp.concatenate((body_velocity,xp.zeros((1,),dtype=actual.dtype)))
    # Approximate follow-through endpoint after the effective head recoils.
    recoil=(actual-impulse/body.racket_effective_mass-torso)*sign
    recoil_speed=norm(recoil,xp)
    braking=xp.maximum(body.racket_braking*(1-.20*fatigue[1]),1e-6)
    braking_time=recoil_speed/braking
    # Recoil follows a curved, decelerating head path toward the body. Check
    # its geometry explicitly instead of clipping a straight endpoint.
    rdir=recoil/xp.maximum(recoil_speed,1e-8)
    arm=xp.maximum(.2,(body.wingspan-body.shoulder_width)/2)+body.racket_reach
    shoulder_z=xp.clip(contact[2],body.height*body.crouch_shoulder_fraction,
                       body.height*body.shoulder_height_fraction+body.jump_height)
    shoulder=xp.stack((0.*shoulder_z,hand_sign*body.shoulder_width/2,shoulder_z))
    inward=shoulder-contact;inward=inward-xp.sum(inward*rdir)*rdir
    inward=inward/xp.maximum(norm(inward,xp),1e-8)
    radii=arm*xp.asarray([.65,.85,1.10],dtype=actual.dtype)
    stop_length=.5*recoil_speed*braking_time;theta=stop_length/radii
    def at(angle):
        return contact[None,:]+(radii*xp.sin(angle))[:,None]*rdir[None,:]+(radii*(1-xp.cos(angle)))[:,None]*inward[None,:]
    ends=at(theta);mid=at(theta/2)
    def inside(p):
        # During follow-through torso rotation enlarges the functional
        # head envelope relative to the fixed contact shoulder.
        return (norm(p-shoulder[None,:],xp)<=1.12*arm)&(p[:,2]>=.04)&(p[:,2]<=body.height+body.overhead_clearance+.10)
    good=inside(ends)&inside(mid)&(recoil_speed**2/radii<=body.racket_radial_acceleration+1e-5)
    i=xp.argmax(good.astype(xp.int32));end=xp.where(xp.any(good),ends[i],contact)
    return xp.any(good),end,braking_time


def solve_impact(incoming,desired,origin,contact,body_velocity,body,fatigue,window,
                 length_fraction,speed_fraction,hitter,ball,hand_sign,xp=np,kind=-1):
    """Inverse desired impulse -> feasible face/head motion -> forward impact.

    A point impact cannot generate arbitrary axial angular impulse. Project
    the requested change onto the plane perpendicular to the linear impulse
    and Coulomb cone, solve the required face normal and racket velocity,
    then enforce the available swing. The actual outcome is the forward
    collision, which may miss the intended target, net or court.
    """
    v=incoming[3:6];w=incoming[6:9];mass=ball.mass
    inertia=mass*ball.radius**2*ball.inertia_ratio
    J=mass*(desired[3:6]-v);mag=norm(J,xp)
    f=1-2*hitter;sign=xp.asarray([f,f,1.],dtype=v.dtype)
    axis=xp.where(mag>1e-8,J/xp.maximum(mag,1e-8),xp.asarray([f,0.,0.],dtype=v.dtype))
    dw=desired[6:9]-w;perp=dw-xp.sum(dw*axis)*axis
    q=perp*(inertia/(ball.radius*xp.maximum(mag,1e-8)))
    qmag=norm(q,xp);qmax=body.racket_friction/xp.sqrt(1+body.racket_friction**2)
    q=q*xp.minimum(1.,qmax/xp.maximum(qmag,1e-8))
    normal=xp.sqrt(xp.maximum(0.,1-xp.sum(q*q)))*axis-xp.cross(axis,q)
    normal=xp.where(kind<0,normal,face_orientation(normal,hitter,window,kind,xp))
    joint_ok,_,_=joint_geometry(contact,normal,body,window,kind,hand_sign,hitter,xp)
    # Legacy direct callers use kind=-1 to audit the v4 impact.
    joint_ok=xp.where(kind<0,True,joint_ok)
    jn=xp.sum(J*normal);jt=J-jn*normal
    r=-ball.radius*normal;surface=v+xp.cross(w,r)
    inv=1/mass+1/body.racket_effective_mass
    # Invert the very same collision kernel's normal and tangential response.
    required=surface+normal*(jn*inv/(1+body.racket_restitution))+jt*(inv+ball.radius**2/inertia)
    torso=xp.concatenate((body_velocity,xp.zeros((1,),dtype=v.dtype)))
    rel=(required-torso)*sign;requested=norm(rel,xp)
    direction=xp.where(requested>1e-8,rel/xp.maximum(requested,1e-8),xp.asarray([1.,0.,0.],dtype=v.dtype))
    cap,prep,length,feasible=swing_capacity(origin,contact,direction,body,fatigue,window,length_fraction,speed_fraction,hand_sign,xp,requested)
    rel=direction*xp.minimum(requested,cap)
    # Contact preceding body translation can contribute but does not bypass
    # bounded arm motion; the resulting collision is still passive.
    actual=rel*sign+torso
    vo,wo,impulse=oblique_collision(v,w,actual,normal,ball,body,xp)
    launch=xp.concatenate((incoming[:3],vo,wo))
    follow_ok,end,braking_time=followthrough(contact,actual,impulse,body_velocity,body,fatigue,hitter,hand_sign,xp)
    feasible=feasible&follow_ok&joint_ok
    return Impact(launch,actual,required,normal,impulse,cap,prep,length,feasible,(requested>cap+1e-4),end,braking_time)
