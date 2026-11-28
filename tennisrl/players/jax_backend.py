"""Batched heterogeneous player reach calculations."""
import jax
import jax.numpy as jnp
from .capabilities import Player, contact_possible


@jax.jit
def can_contact(player_xy, ball_xyz, time, player=Player()):
    return contact_possible(player_xy, ball_xyz, time, player, jnp)


@jax.jit
def batch_can_contact(player_xy, ball_xyz, times, players):
    """players is a Player pytree with each leaf a vector of batch length."""
    return jax.vmap(can_contact)(player_xy, ball_xyz, times, players)
