"""Pure array kernels; no Python data-dependent branches or hidden state.

Coordinates: x along court, y across, z vertical. State contains xyz position
(m), velocity (m/s), angular velocity (rad/s) in that order. Right-hand rule.
For flight in +x, +y spin produces downward Magnus acceleration (topspin).
"""
from .model import Event, Flight, Shot


def acceleration_components(state, ball, air, xp):
    velocity = state[3:6]
    spin = state[6:9]
    relative = velocity - xp.asarray(air.wind, dtype=state.dtype)
    speed = xp.linalg.norm(relative)
    cross = xp.cross(spin, relative)
    # Lift coefficient grows with transverse spin ratio and saturates.
    cross_norm = xp.linalg.norm(cross)
    ratio = ball.radius * cross_norm / xp.maximum(speed * speed, 1e-12)
    lift = xp.minimum(ball.lift_slope * ratio, ball.lift_limit)
    scale = 0.5 * air.density * xp.pi * ball.radius**2 / ball.mass
    drag_acc = -scale * ball.drag * speed * relative
    lift_acc = scale * speed**2 * lift * cross / xp.maximum(cross_norm, 1e-12)
    gravity = xp.asarray([0., 0., -1.], dtype=state.dtype) * air.gravity
    return gravity,drag_acc,lift_acc


def derivative(state,ball,air,xp):
    g,drag,lift=acceleration_components(state,ball,air,xp)
    return xp.concatenate((state[3:6],g+drag+lift,-ball.spin_decay*state[6:9]))


def topspin_rpm(state,air,xp):
    relative=state[3:6]-xp.asarray(air.wind,dtype=state.dtype)
    axis=xp.stack((-relative[1],relative[0],xp.asarray(0.,dtype=state.dtype)))
    axis=axis/xp.maximum(xp.linalg.norm(axis),1e-8)
    return xp.dot(state[6:9],axis)*60/(2*xp.pi)


def kinetic_energy(state,ball,xp):
    """Ball translation plus rotation, in joules (not gravitational potential)."""
    inertia=ball.inertia_ratio*ball.mass*ball.radius**2
    return .5*ball.mass*xp.sum(state[3:6]**2)+.5*inertia*xp.sum(state[6:9]**2)


def rk4(state, dt, ball, air, xp):
    k1 = derivative(state, ball, air, xp)
    k2 = derivative(state + dt * k1 / 2, ball, air, xp)
    k3 = derivative(state + dt * k2 / 2, ball, air, xp)
    k4 = derivative(state + dt * k3, ball, air, xp)
    return state + dt * (k1 + 2*k2 + 2*k3 + k4) / 6


def net_height(y, court, xp):
    fraction = xp.minimum(xp.abs(y) / court.net_half_width, 1.)
    return court.net_center_height + fraction * (court.net_side_height - court.net_center_height)


def _fraction(a, b, threshold, xp):
    denom = b - a
    denom = xp.where(xp.abs(denom) > 1e-12, denom, 1.)
    return xp.clip((threshold - a) / denom, 0., 1.)


def step(state, dt, ball, air, court, xp):
    """RK4 with first-event interpolation within a step.

    Approximates net contact at the center's plane crossing, using a radius
    margin for height/width; not a full deforming ball/net contact solver.
    """
    candidate = rk4(state, dt, ball, air, xp)
    ground = (candidate[2] <= ball.radius) & (candidate[5] < 0)
    ground_fraction = _fraction(state[2], candidate[2], ball.radius, xp)
    crosses = ((state[0] < 0) & (candidate[0] >= 0)) | ((state[0] > 0) & (candidate[0] <= 0))
    net_fraction = _fraction(state[0], candidate[0], 0., xp)
    at_net = state + net_fraction * (candidate - state)
    net = (crosses & (xp.abs(at_net[1]) <= court.net_half_width + ball.radius)
           & (at_net[2] - ball.radius <= net_height(at_net[1], court, xp)))
    g = xp.where(ground, ground_fraction, 2.)
    n = xp.where(net, net_fraction, 2.)
    event = xp.where(g <= 1., int(Event.GROUND), int(Event.TIMEOUT))
    event = xp.where((n <= 1.) & (n < g), int(Event.NET), event)
    fraction = xp.minimum(1., xp.minimum(g, n))
    impact = rk4(state, dt * fraction, ball, air, xp)
    # Snap event coordinates to the collision plane to avoid penetration.
    pos = xp.stack((xp.where(event == int(Event.NET), 0., impact[0]),
                    impact[1],
                    xp.where(event == int(Event.GROUND), ball.radius, impact[2])))
    return xp.concatenate((pos, impact[3:])), dt * fraction, event.astype(xp.int32)


def bounce(state, ball, surface, xp):
    """Impulse model with normal restitution and tangential spin transfer.

    Resolve normal impact first. The tangential impulse per mass opposes the
    contact slip and is limited by Coulomb friction, including rotational
    inertia. An extra surface-dependent translational retention models
    deformation/rolling loss not captured by a rigid point impulse.
    """
    v = state[3:6]
    w = state[6:9]
    contact = xp.asarray([0., 0., -1.], dtype=state.dtype) * ball.radius
    slip = v + xp.cross(w, contact)
    slip = xp.concatenate((slip[:2], xp.zeros_like(slip[2:])))
    normal = (1 + surface.restitution) * xp.maximum(0., -v[2])
    stick_impulse = -slip / (1 + 1 / ball.inertia_ratio)
    norm = xp.linalg.norm(stick_impulse)
    impulse = stick_impulse * xp.minimum(1., surface.friction * normal / xp.maximum(norm, 1e-12))
    tangential = (v[:2] + impulse[:2]) * surface.tangential_retention
    rebound_v = xp.concatenate((tangential, xp.reshape(-surface.restitution * v[2], (1,))))
    rebound_w = w + xp.cross(contact, impulse) / (ball.inertia_ratio * ball.radius**2)
    rebound_p = xp.concatenate((state[:2], xp.reshape(xp.asarray(ball.radius, dtype=state.dtype), (1,))))
    result = xp.concatenate((rebound_p, rebound_v, rebound_w))
    return xp.where(v[2] < 0, result, state)


def in_bounds(position, target_side, court, xp, service_side=0):
    """Court lines inclusive; target_side +/-1, service_side +/-1 or 0 (rally).

    Service side is in global y coordinates; caller determines correct box.
    Distance to the closed rectangle handles the configurable circular
    contact patch, including corners.
    """
    depth = xp.where(service_side == 0, court.half_length, court.service_depth)
    x = position[0] * target_side
    y = xp.where(service_side == 0, xp.abs(position[1]), position[1] * service_side)
    ymin = xp.where(service_side == 0, -court.half_width, 0.)
    dx = xp.maximum(xp.maximum(-x, x - depth), 0.)
    dy = xp.maximum(xp.maximum(ymin - y, y - court.half_width), 0.)
    return dx * dx + dy * dy <= court.contact_patch_radius**2
