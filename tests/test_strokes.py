import unittest
import numpy as np
try:
    import jax
    import jax.numpy as jnp
except ImportError:
    jax=None


@unittest.skipIf(jax is None,"JAX required for stochastic execution")
class StrokeTests(unittest.TestCase):
    def setUp(self):
        from tennisrl.players.profiles import default_profile
        from tennisrl.physics import Ball,Atmosphere,make_state
        self.profile=default_profile()
        self.ball=Ball();self.air=Atmosphere()
        self.incoming=jnp.asarray(make_state([-9,0,1.1],[-20,0,2],[0,-2000,0]),dtype=jnp.float32)
        self.pos=jnp.array([-9.,.6]);self.vel=jnp.zeros(2)
        from tennisrl.env.action import Action
        self.action=Action(jnp.array([9.,1.5]),jnp.float32(.55),jnp.array([0.,.55,0.]),jnp.int32(0),jnp.array([-10.,0.]))

    def test_deterministic_aim_and_spin(self):
        from tennisrl.env.action import execute
        from tennisrl.physics import flight,Event
        f=jax.jit(execute)
        result=f(jax.random.key(1),self.action,self.incoming,self.pos,self.vel,jnp.zeros(4),0.,
                 self.profile,0,1,self.ball,self.air,0.)
        self.assertFalse(result.missed)
        self.assertLess(float(result.residual),.15)
        actual=flight(np.asarray(result.launch))
        self.assertEqual(actual.event,Event.GROUND)
        np.testing.assert_allclose(actual.state[:2],self.action.target,atol=.2)
        self.assertGreater(float(result.launch[7]),0)
        self.assertLess(np.linalg.norm(result.launch[3:6]),self.profile.strokes.max_speed[0])

    def test_seeded_execution_and_fatigue(self):
        from tennisrl.env.action import execute
        f=jax.jit(execute)
        args=(self.action,self.incoming,self.pos,self.vel)
        tail=(0.,self.profile,0,1,self.ball,self.air)
        a=f(jax.random.key(3),*args,jnp.zeros(4),*tail)
        b=f(jax.random.key(3),*args,jnp.zeros(4),*tail)
        c=f(jax.random.key(4),*args,jnp.zeros(4),*tail)
        np.testing.assert_array_equal(a.launch,b.launch)
        self.assertFalse(np.array_equal(a.sampled_target,c.sampled_target))
        tired=f(jax.random.key(3),*args,jnp.full(4,.9),*tail)
        self.assertGreater(float(tired.failure_prob),float(a.failure_prob))
        self.assertGreater(float(tired.recovery_delay),float(a.recovery_delay))
        self.assertGreater(np.linalg.norm(tired.sampled_target-self.action.target),
                           np.linalg.norm(a.sampled_target-self.action.target))
