"""Two narrow, front-facing 3D contact shells, not a reach circle.

The horizontal section at each ball height has a fixed forward center
for both arms and curved lateral centers derived from functional arm
extension. Widths are total tolerances in meters; depth is independently
bounded. Player yaw is currently net-facing in the court frame.
"""
import numpy as np
from .fatigue import effective_body


def geometry(z,body,fatigue,handedness,hitter,xp=np,fatigue_params=None,ball_radius=.0335,stroke=-1):
    """Return (two global horizontal offsets, two widths, depth, height_valid).

    Index 0=forehand, 1=backhand. Arms originate at opposite shoulders.
    Shoulder height shifts between crouch and jumping extension; the
    shell curves inward at low/high contacts. Both sides share a forward
    center; there is no central or rear strike band.
    """
    b=effective_body(body,fatigue,fatigue_params,xp)
    # Wingspan = shoulder width + both arms; asymmetry redistributes length.
    arm=xp.maximum(.2,(b.wingspan-b.shoulder_width)/2)
    dominant=arm*(1+b.arm_asymmetry)
    nondominant=arm*(1-b.arm_asymmetry)
    backarm=xp.where(b.backhand_hands==2,xp.minimum(dominant,nondominant),dominant)
    # Stroke IDs: forehand/backhand=0/1, slice=2, drop=3, lob=4,
    # volley=5, half-volley=6, overhead=7. One-handed compact reaches
    # extend farther than the two-handed backhand drive without widening
    # the narrow contact precision bands.
    compact=(stroke==2)|(stroke==3)|(stroke==5)|(stroke==6)|(stroke==8)
    extension=xp.where((stroke==5)|(stroke==2),.96,xp.where(compact,.90,b.strike_extension))
    backarm=xp.where(compact,dominant,backarm)
    backfactor=xp.where(compact,.98,b.backhand_reach_factor)
    radii=xp.stack(((dominant+b.racket_reach)*extension,
                    (backarm+b.racket_reach)*extension*backfactor))
    forward=xp.where(stroke==5,.49,xp.where(stroke==2,.51,b.strike_forward))*b.height/1.83
    # A low lunge can lower either shoulder far enough for ankle-height
    # contact; the actual lateral extension still shrinks near the floor.
    crouch=xp.minimum(b.height*b.crouch_shoulder_fraction,
                      z+xp.sqrt(xp.maximum(xp.min(radii)**2-forward**2,.02))*.96)
    shoulder=xp.clip(z,crouch,b.height*b.shoulder_height_fraction+b.jump_height)
    dz=z-shoulder
    # Crouching/extension approximates downward reach at ankle/floor level.
    residual=radii**2-forward**2-dz**2
    lateral=b.shoulder_width/2+xp.sqrt(xp.maximum(residual,.08**2))
    lateral=xp.maximum(lateral,.35)
    f=1-2*hitter
    side=-handedness*f
    offsets=xp.stack((xp.stack((f*forward,side*lateral[0])),
                      xp.stack((f*forward,-side*lateral[1]))))
    widths=xp.stack((xp.clip(b.forehand_width,.1524,.3048),xp.clip(b.backhand_width,.035,.1524)))
    # No contact above roughly 2 ft above head. Low reaches extend to ball radius.
    valid=(z>=ball_radius-1e-6)&(z<=b.height+b.overhead_clearance)&(residual>=-.12)
    return offsets,widths,xp.clip(b.strike_depth_width,.10,.40),valid


def sides(position,ball_position,body,fatigue,handedness,hitter,xp=np,fatigue_params=None,ball_radius=.0335,stroke=-1):
    offsets,widths,depth,valid=geometry(ball_position[2],body,fatigue,handedness,hitter,xp,fatigue_params,ball_radius,stroke)
    delta=xp.asarray(ball_position[:2])-xp.asarray(position)
    error=delta[None,:]-offsets
    # Bounded rectangular section of the curved shell. Narrow lateral interval
    # is independent of the depth tolerance; no broad radius can hit the ball.
    ordinary=geometry(ball_position[2],body,fatigue,handedness,hitter,xp,fatigue_params,ball_radius,-1)[0]
    # Compact strokes can adjust elbow extension continuously between their
    # ordinary and fully extended centers. The width of each precision band
    # is unchanged; this is an active reach range, not a larger racket.
    compact=(stroke==2)|(stroke==3)|(stroke==5)|(stroke==6)|(stroke==8)
    lo=xp.minimum(ordinary[:,1],offsets[:,1])-widths/2
    hi=xp.maximum(ordinary[:,1],offsets[:,1])+widths/2
    lateral=xp.where(compact,(delta[1]>=lo-1e-6)&(delta[1]<=hi+1e-6),xp.abs(error[:,1])<=widths/2+1e-6)
    return valid&(xp.abs(error[:,0])<=depth/2+1e-6)&lateral


def contact_side(position,ball_position,body,fatigue,handedness,hitter,xp=np,fatigue_params=None,ball_radius=.0335,stroke=-1):
    matched=sides(position,ball_position,body,fatigue,handedness,hitter,xp,fatigue_params,ball_radius,stroke)
    return xp.where(matched[0],0,xp.where(matched[1],1,-1))


def body_targets(ball_position,body,fatigue,handedness,hitter,xp=np,fatigue_params=None,ball_radius=.0335,stroke=-1):
    offsets,widths,depth,valid=geometry(ball_position[2],body,fatigue,handedness,hitter,xp,fatigue_params,ball_radius,stroke)
    return xp.asarray(ball_position[:2])[None,:]-offsets,widths,depth,valid


# Candidate envelopes used by both receiver planning and actual contact.
# Drives (base), slice, compact volley, overhead; each has two sides.
FAMILY_IDS=(-1,2,5,7)


def drive_height_limit(body):
    """Provisional upper envelope for a full across-body drive.

    The overhead reach envelope is not the drive envelope: an ordinary
    drive can reach somewhat beyond standing height during a jump, but
    not use the entire overhead clearance. Half the available vertical
    jump is a transparent synthetic biomechanical prior for this stroke.
    """
    return body.height+.5*body.jump_height


def height_eligible(z,body,stroke,xp=np):
    drive=(stroke==0)|(stroke==1)|(stroke==9)
    return xp.logical_not(drive)|(z<=drive_height_limit(body))


def options(z,body,fatigue,handedness,hitter,bounces,xp=np,fatigue_params=None,ball_radius=.0335,capability=None):
    """Flatten four stroke-family shells, with physically eligible contact flags."""
    a=[geometry(z,body,fatigue,handedness,hitter,xp,fatigue_params,ball_radius,k) for k in FAMILY_IDS]
    offsets=xp.concatenate([v[0] for v in a],axis=0);widths=xp.concatenate([v[1] for v in a]);depth=xp.concatenate([xp.broadcast_to(v[2],(2,)) for v in a])
    b=effective_body(body,fatigue,fatigue_params,xp)
    allowed=xp.stack(((bounces==0)|(z<=drive_height_limit(b)),bounces>0,bounces==0,z>=.90*body.height))
    valid=xp.concatenate([v[3] & allowed[i] for i,v in enumerate(a)])
    kinds=xp.stack((xp.where(bounces==0,5,0),xp.where(bounces==0,5,1),xp.asarray(2),xp.asarray(2),xp.asarray(5),xp.asarray(5),xp.asarray(7),xp.asarray(7))).astype(xp.int32)
    if capability is not None:
        from . import contact_map
        extra=contact_map.options(capability,z,body,handedness,hitter,bounces,xp)
        return tuple(xp.concatenate((a,b),axis=0) for a,b in zip((offsets,widths,depth,valid,kinds),extra))
    return offsets,widths,depth,valid,kinds


def matching_options(position,ball_position,body,fatigue,handedness,hitter,bounces,xp=np,fatigue_params=None,ball_radius=.0335,capability=None):
    offsets,widths,depth,valid,kinds=options(ball_position[2],body,fatigue,handedness,hitter,bounces,xp,fatigue_params,ball_radius)
    err=xp.asarray(ball_position[:2])-xp.asarray(position)-offsets
    delta=xp.asarray(ball_position[:2])-xp.asarray(position)
    base=xp.tile(offsets[:2,1],4)
    compact=xp.asarray([False,False,True,True,True,True,False,False])
    lo=xp.minimum(base,offsets[:,1])-widths/2;hi=xp.maximum(base,offsets[:,1])+widths/2
    lateral=xp.where(compact,(delta[1]>=lo-1e-6)&(delta[1]<=hi+1e-6),xp.abs(err[:,1])<=widths/2+1e-6)
    matched=valid&(xp.abs(err[:,0])<=depth/2+1e-6)&lateral
    if capability is not None:
        from . import contact_map
        local=xp.concatenate((delta*(1-2*hitter),xp.reshape(ball_position[2],(1,))))
        extra,extra_kinds=contact_map.match(capability,local,body,handedness,bounces,xp)
        return xp.concatenate((matched,extra)),xp.concatenate((kinds,extra_kinds))
    return matched,kinds
