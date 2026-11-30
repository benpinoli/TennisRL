"""Broad physics priors for robustness experiments, not fitted distributions."""
import jax
import jax.numpy as jnp
from tennisrl.physics import Surface


def sample_world(key,base):
    """One shared randomized environment per training batch."""
    k1,k2,k3=jax.random.split(key,3)
    surface=jax.random.randint(k1,(),0,3)
    # Ranges informed by ITF/Cross discussion, deliberately broad; actual
    # effective rigid-model calibration is separate. hard, clay, grass.
    lower=jnp.array([[.73,.52,.83],[.80,.65,.83],[.65,.40,.86]])
    upper=jnp.array([[.85,.72,.99],[.94,.85,1.],[.83,.61,1.]])
    values=lower[surface]+jax.random.uniform(k2,(3,))*(upper[surface]-lower[surface])
    e,mu,retention=values
    u=jax.random.uniform(k3,(10,))
    ball=base.ball._replace(drag=.45+.23*u[0],lift_slope=.55+.50*u[1],
                            spin_decay=.03+.13*u[2],lift_limit=.30+.18*u[3])
    air=base.air._replace(density=.95+.34*u[4],wind=(4*u[5]-2,4*u[6]-2,.30*u[7]-.15))
    world=base._replace(ball=ball,air=air,surface=Surface(e,mu,retention),
                        noise_scale=base.noise_scale*(.8+.4*u[8]),
                        shoe_traction=jnp.array([.85,.68,.58])[surface])
    return world,surface
