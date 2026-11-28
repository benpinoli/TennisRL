"""Two narrow, front-facing 3D contact shells, not a reach circle.

The horizontal section at each ball height has a fixed forward center
for both arms and curved lateral centers derived from functional arm
extension. Widths are total tolerances in meters; depth is independently
bounded. Player yaw is currently net-facing in the court frame.
"""
import numpy as np
from .fatigue import effective_body


def geometry(z,body,fatigue,handedness,hitter,xp=np,fatigue_params=None,ball_radius=.0335):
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
    radii=xp.stack(((dominant+b.racket_reach)*b.strike_extension,
                    (backarm+b.racket_reach)*b.strike_extension*b.backhand_reach_factor))
    forward=b.strike_forward*b.height/1.83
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


def sides(position,ball_position,body,fatigue,handedness,hitter,xp=np,fatigue_params=None,ball_radius=.0335):
    offsets,widths,depth,valid=geometry(ball_position[2],body,fatigue,handedness,hitter,xp,fatigue_params,ball_radius)
    delta=xp.asarray(ball_position[:2])-xp.asarray(position)
    error=delta[None,:]-offsets
    # Bounded rectangular section of the curved shell. Narrow lateral interval
    # is independent of the depth tolerance; no broad radius can hit the ball.
    return valid&(xp.abs(error[:,0])<=depth/2+1e-6)&(xp.abs(error[:,1])<=widths/2+1e-6)


def contact_side(position,ball_position,body,fatigue,handedness,hitter,xp=np,fatigue_params=None,ball_radius=.0335):
    matched=sides(position,ball_position,body,fatigue,handedness,hitter,xp,fatigue_params,ball_radius)
    return xp.where(matched[0],0,xp.where(matched[1],1,-1))


def body_targets(ball_position,body,fatigue,handedness,hitter,xp=np,fatigue_params=None,ball_radius=.0335):
    offsets,widths,depth,valid=geometry(ball_position[2],body,fatigue,handedness,hitter,xp,fatigue_params,ball_radius)
    return xp.asarray(ball_position[:2])[None,:]-offsets,widths,depth,valid
