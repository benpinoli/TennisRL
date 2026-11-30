"""Functional planar movement, respecting acceleration, braking and turning."""
import numpy as np
from .fatigue import effective_body


def advance(position, velocity, target, dt, body, fatigue, xp=np, fatigue_params=None,
            split_fraction=0.,split_peak=0.,traction=np.inf,run_through=False):
    """One time step of movement toward target with bounded acceleration.

    Movement may continue during reaction delay by passing a distant target
    along the current direction; callers can also command braking.
    Direction changes are rate limited, not instantaneous.
    """
    position,velocity,target=map(xp.asarray,(position,velocity,target))
    b = effective_body(body,fatigue,fatigue_params,xp)
    offset = target-position
    distance = xp.linalg.norm(offset)
    direction = offset/xp.maximum(distance,1e-8)
    speed = xp.linalg.norm(velocity)
    axis_limit = b.max_speed*xp.sqrt(direction[0]**2 + (b.lateral_speed_fraction*direction[1])**2)
    desired_speed = xp.minimum(axis_limit,xp.sqrt(2*b.braking*distance))
    desired_speed = xp.where(run_through & (distance>.005),axis_limit,desired_speed)
    unturned_desired=direction*desired_speed
    heading = xp.arctan2(velocity[1],velocity[0])
    target_heading = xp.arctan2(direction[1],direction[0])
    delta = xp.arctan2(xp.sin(target_heading-heading),xp.cos(target_heading-heading))
    turn = xp.clip(delta,-b.turn_rate*dt,b.turn_rate*dt)
    turned = xp.stack((xp.cos(heading+turn),xp.sin(heading+turn)))
    desired_direction = xp.where(speed>.15,turned,direction)
    # Brake when target lies behind current momentum.
    desired_speed = xp.where(speed>.15,desired_speed*xp.maximum(.15,xp.cos(delta)),desired_speed)
    desired = desired_direction*desired_speed
    # A planted foot can apply force in any direction; actual velocity still
    # changes only by the bounded force over dt. Never rotate momentum instantly.
    desired = xp.where(split_fraction>0.,desired+split_fraction*(unturned_desired-desired),desired)
    change = desired-velocity
    decelerating = xp.dot(velocity,change)<0
    limit = xp.where(decelerating,b.braking,b.acceleration)
    limit = limit+split_fraction*xp.maximum(0.,xp.minimum(split_peak,traction)-limit)
    dv = change*xp.minimum(1.,limit*dt/xp.maximum(xp.linalg.norm(change),1e-8))
    next_velocity = velocity+dv
    next_position = position+(velocity+next_velocity)*(.5*dt)
    # Approximate workload by speed and muscular effort relative to limits.
    effort = movement_effort(next_velocity,dv,dt,body,fatigue,xp,fatigue_params)
    return next_position,next_velocity,effort


def reach_radius(ball_z, body, fatigue, xp=np, fatigue_params=None):
    """Horizontal racket-reach envelope at a given contact height."""
    b = effective_body(body,fatigue,fatigue_params,xp)
    shoulder = b.height*b.shoulder_height_fraction
    shoulder_level = xp.clip(ball_z,b.height*b.crouch_shoulder_fraction,shoulder+b.jump_height)
    vertical = xp.abs(ball_z-shoulder_level)
    radius = b.wingspan/2+b.racket_reach
    valid = (ball_z >= b.height*b.min_contact_fraction) & (vertical <= radius)
    return xp.where(valid,xp.sqrt(xp.maximum(0.,radius**2-vertical**2)), -1.)


def can_reach(position,ball_position,body,fatigue,xp=np,fatigue_params=None):
    radius = reach_radius(ball_position[2],body,fatigue,xp,fatigue_params)
    return (radius>=0) & (xp.linalg.norm(ball_position[:2]-position)<=radius)



def movement_effort(velocity,dv,dt,body,fatigue,xp=np,fatigue_params=None):
    """Nonlinear sprint workload: speed cubed and acceleration squared.

    Fast bursts cost disproportionately more than jogging. Existing
    fatigue increases the effort required for a given absolute speed.
    """
    from .fatigue import effective_fatigue
    legs,_,_,endurance=effective_fatigue(fatigue,fatigue_params,xp)
    v=xp.linalg.norm(velocity)/xp.maximum(body.max_speed,1e-6)
    a=xp.linalg.norm(dv)/xp.maximum(body.acceleration*dt,1e-8)
    return xp.clip((.64*v**3+.36*a**2)*xp.sqrt(body.mass/78.)*
                   (1+.5*legs+.3*endurance),0.,1.)
