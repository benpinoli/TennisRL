"""Replay must preserve the actual competitive simulator trajectory."""
import unittest
import numpy as np
try:
    import jax
    import jax.numpy as jnp
except ImportError:
    jax=None


@unittest.skipIf(jax is None,"JAX required")
class ReplayTests(unittest.TestCase):
    def test_replay_matches_unrecorded_point(self):
        from tennisrl.env.state import World,stack_profiles,sample_state,observe
        from tennisrl.players.profiles import default_profile
        from tennisrl.policies import network
        from tennisrl.evaluation.policies import point
        from tennisrl.evaluation.replay import record_point
        profiles=stack_profiles(default_profile(),default_profile())
        world=World(max_shots=8,noise_scale=0.)
        state=sample_state(jax.random.key(20),profiles,world,0.,0.)
        dim=observe(state,profiles,state.hitter,world=world).shape[0]
        bank=network.bank_from(network.initialize(jax.random.key(0),dim,16),1)
        kinds=jnp.zeros(2,jnp.int32)
        key=jax.random.key(51)
        recorded=record_point(key,state,profiles,kinds,bank,world)
        original=jax.jit(point)(key,state,profiles,kinds,bank,world)
        self.assertEqual(recorded["winner"],int(original.state.winner))
        self.assertEqual(len(recorded["shots"]),int(original.shot_attempts))
        self.assertAlmostEqual(recorded["duration"],float(original.state.elapsed),delta=1/360)  # fused/unfused float32 substep tolerance
        times=[f["t"] for f in recorded["frames"]]
        self.assertTrue(all(a<=b for a,b in zip(times,times[1:])))
        self.assertAlmostEqual(times[-1],recorded["duration"],places=5)
        self.assertTrue(all(np.isfinite(f["ball"]).all() for f in recorded["frames"]))
