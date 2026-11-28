import unittest
import numpy as np
from tennisrl.physics import flight, shot, make_state

try:
    import jax
    import jax.numpy as jnp
    from tennisrl.physics import jax_backend
except ImportError:
    jax = None


@unittest.skipIf(jax is None, "Install tennisrl[jax] to test accelerator backend")
class JaxPhysicsTests(unittest.TestCase):
    def test_batch_matches_reference(self):
        states = np.stack([
            make_state([-8,0,2], [18,0,3], [0,1200,0]),
            make_state([-4,0,.45],[20,0,0]),
            make_state([8,1,2],[-18,1,4],[0,-2000,300]),
            make_state([-8,0,2],[30,2,4],[0,0,1500]),
        ])
        results = jax_backend.batch_flight(jnp.asarray(states,dtype=jnp.float32))
        for i,state in enumerate(states):
            ref = flight(state)
            self.assertEqual(int(results.event[i]),ref.event)
            self.assertAlmostEqual(float(results.time[i]),ref.time,places=4)
            np.testing.assert_allclose(results.state[i],ref.state,rtol=3e-5,atol=3e-4)

    def test_batch_shot_matches_reference(self):
        states = np.stack([make_state([-8,0,2],[18,0,3],[0,1200,0]),
                           make_state([-4,0,.45],[20,0,0])])
        results = jax_backend.batch_shot(jnp.asarray(states,dtype=jnp.float32),jnp.array([1,1]))
        for i,state in enumerate(states):
            ref = shot(state,1)
            self.assertEqual(bool(results.in_bounds[i]),ref.in_bounds)
            self.assertEqual(int(results.second.event[i]),ref.second.event)
            np.testing.assert_allclose(results.rebound[i],ref.rebound,rtol=4e-5,atol=5e-4)
            np.testing.assert_allclose(results.second.state[i],ref.second.state,rtol=5e-5,atol=5e-4)

    def test_heterogeneous_players(self):
        from tennisrl.players import Player
        from tennisrl.players.jax_backend import batch_can_contact
        short = Player(height=1.65,wingspan=1.65)
        tall = Player(height=2.,wingspan=2.05)
        population = jax.tree.map(lambda a,b: jnp.array([a,b]),short,tall)
        can = batch_can_contact(jnp.zeros((2,2)),jnp.array([[0.,0.,3.3],[0.,0.,3.3]]),
                                jnp.array([.2,.2]),population)
        np.testing.assert_array_equal(can,[False,True])

    def test_float64_when_enabled(self):
        previous = jax.config.x64_enabled
        jax.config.update('jax_enable_x64', True)
        try:
            state = make_state([-8,0,2],[18,0,3],[0,1200,0])
            result = jax_backend.flight(jnp.asarray(state))
            expected = flight(state)
            self.assertEqual(result.state.dtype,jnp.float64)
            np.testing.assert_allclose(result.state,expected.state,atol=1e-9)
        finally:
            jax.config.update('jax_enable_x64', previous)
