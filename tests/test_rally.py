import unittest
import numpy as np
try:
    import jax
    import jax.numpy as jnp
except ImportError:
    jax=None


@unittest.skipIf(jax is None,"JAX required for rally")
class RallyTests(unittest.TestCase):
    def setUp(self):
        from tennisrl.players.profiles import default_profile
        from tennisrl.env.state import stack_profiles,World,sample_state
        from tennisrl.env.action import Action,preferred_stroke
        self.profiles=stack_profiles(default_profile(),default_profile())
        self.world=World(noise_scale=0.,strike_mode=0,racket_mode=0)
        self.state=sample_state(jax.random.key(42),self.profiles,self.world,0.,0.)
        self.action=Action(jnp.array([9.,0.]),jnp.float32(.45),jnp.array([0.,.45,0.]),
                           jnp.int32(0),jnp.array([-10.,0.]))

    def test_state_distribution_and_fatigue_independent(self):
        from tennisrl.env.state import sample_state,validate_state
        for i in range(20):
            state=sample_state(jax.random.key(i),self.profiles,self.world)
            validate_state(state,self.profiles,self.world)
            self.assertEqual(float(state.elapsed),0.)
            self.assertEqual(int(state.shot_count),0)
        fresh=sample_state(jax.random.key(11),self.profiles,self.world,0.,0.)
        tired=sample_state(jax.random.key(11),self.profiles,self.world,.9,.9)
        np.testing.assert_allclose(fresh.fatigue,0)
        np.testing.assert_allclose(tired.fatigue,.9)
        self.assertEqual(fresh.hitter,tired.hitter)
        self.assertEqual(fresh.elapsed,tired.elapsed)

    def test_transition_reproducibility_and_fatigue(self):
        from tennisrl.env.rally import step
        from tennisrl.env.state import validate_state
        a,info=step(jax.random.key(5),self.state,self.action,self.profiles,self.world)
        b,other=step(jax.random.key(5),self.state,self.action,self.profiles,self.world)
        for x,y in zip(jax.tree.leaves(a),jax.tree.leaves(b)):
            np.testing.assert_array_equal(x,y)
        self.assertEqual(int(a.shot_count),1)
        self.assertTrue(np.all(np.asarray(a.fatigue)>=0))
        self.assertTrue(np.all(np.asarray(a.fatigue)<=1))
        self.assertGreater(float(a.fatigue[self.state.hitter,1]),0)
        self.assertTrue(info.launched)
        if not a.done:
            self.assertEqual(int(a.hitter),1-int(self.state.hitter))
            validate_state(a,self.profiles,self.world)
        else:
            self.assertIn(int(a.winner),[-1,0,1])

    def test_terminal_noop(self):
        from tennisrl.env.rally import step
        from tennisrl.env.state import Reason
        state=self.state._replace(done=jnp.bool_(True),winner=jnp.int32(0),reason=jnp.int32(Reason.DOUBLE_BOUNCE))
        next_state,info=step(jax.random.key(1),state,self.action,self.profiles,self.world)
        for x,y in zip(jax.tree.leaves(state),jax.tree.leaves(next_state)):
            np.testing.assert_array_equal(x,y)
        self.assertFalse(info.launched)

    def test_mirror_symmetry_without_noise(self):
        from tennisrl.env.rally import step
        s=self.state
        # Rotate court by 180 degrees and exchange indices.
        mirror=s._replace(ball=s.ball*jnp.tile(jnp.array([-1.,-1.,1.]),3),
                          positions=-s.positions[::-1],velocities=-s.velocities[::-1],
                          fatigue=s.fatigue[::-1],readiness=s.readiness[::-1],pressure=s.pressure[::-1],
                          hitter=1-s.hitter)
        a,ia=step(jax.random.key(2),s,self.action,self.profiles,self.world)
        b,ib=step(jax.random.key(2),mirror,self.action,self.profiles,self.world)
        self.assertEqual(int(a.reason),int(b.reason))
        self.assertEqual(int(a.winner),-1 if b.winner==-1 else 1-int(b.winner))
        np.testing.assert_allclose(a.ball,b.ball*jnp.tile(jnp.array([-1.,-1.,1.]),3),atol=1e-4)
        np.testing.assert_allclose(a.positions,-b.positions[::-1],atol=1e-4)
        np.testing.assert_allclose(a.fatigue,b.fatigue[::-1],atol=1e-5)

    def test_heterogeneous_batch_and_terminal_validity(self):
        from tennisrl.players.profiles import sample_population
        from tennisrl.env.state import stack_profiles,validate_state
        from tennisrl.evaluation.rollout import sample_batch,baseline_batch
        n=8
        _,population=sample_population(8,n*2)
        profiles=stack_profiles(*[stack_profiles(population[i*2],population[i*2+1]) for i in range(n)])
        keys=jax.random.split(jax.random.key(17),n*2).reshape(2,n)
        states=sample_batch(keys[0],profiles,self.world)
        for i in range(n):
            validate_state(jax.tree.map(lambda x:x[i],states),jax.tree.map(lambda x:x[i],profiles),self.world)
        result=baseline_batch(keys[1],states,profiles,jnp.zeros((n,2),jnp.int32),self.world._replace(max_shots=10))
        self.assertTrue(np.all(result.state.done))
        self.assertTrue(np.all(np.asarray(result.shot_attempts)>0))
        self.assertTrue(np.all(np.asarray(result.shot_attempts)<=10))
        self.assertTrue(np.all(np.isfinite(result.state.fatigue)))
        self.assertTrue(np.all((result.state.fatigue>=0)&(result.state.fatigue<=1)))
        self.assertTrue(np.all(np.asarray(result.state.reason)!=7))
        self.assertTrue(np.all(np.asarray(result.state.winner)>=-1))

    def test_preparation_pressure_and_observation(self):
        from tennisrl.env.state import observe
        from tennisrl.env.action import execute
        s=self.state
        p=jax.tree.map(lambda a:a[s.hitter],self.profiles)
        args=(jax.random.key(0),self.action,s.ball,s.positions[s.hitter],s.velocities[s.hitter],s.fatigue[s.hitter])
        tail=(p,s.hitter,s.incoming_bounces,self.world.ball,self.world.air,0.)
        ready=execute(*args,0.,*tail,1.)
        pressured=execute(*args,1.,*tail,.01)
        self.assertGreater(float(pressured.failure_prob),float(ready.failure_prob))
        obs=observe(s,self.profiles,s.hitter)
        changed=s._replace(fatigue=s.fatigue.at[1-s.hitter].set(jnp.ones(4)))
        np.testing.assert_array_equal(obs,observe(changed,self.profiles,s.hitter))
        self.assertFalse(np.array_equal(observe(s,self.profiles,s.hitter,oracle=True),
                                        observe(changed,self.profiles,s.hitter,oracle=True)))

    def test_arbitrary_inflight_snapshot(self):
        from tennisrl.env.inflight import make_flight_snapshot,advance_from_flight
        from tennisrl.env.state import validate_state
        from tennisrl.physics import make_state
        # An observed ball already on receiver's half after one legal bounce.
        snap=make_flight_snapshot(make_state([6.,0.,1.0],[9.,0.,2.],[0,2000,0]),
            [[-9.,0.],[7.8,0.]],[[0.,0.],[0.,0.]],[[.4,.3,.2,.5],[.3,.4,.2,.6]],
            0,1,0.,.25,[-9.,0.],world=self.world)
        result,details=advance_from_flight(jax.random.key(0),snap,self.profiles,self.world)
        self.assertTrue(details.contact)
        self.assertFalse(result.done)
        self.assertEqual(int(result.hitter),1)
        self.assertEqual(int(result.incoming_bounces),1)
        self.assertEqual(int(result.shot_count),0)
        validate_state(result,self.profiles,self.world)
        self.assertGreater(float(result.elapsed),0.)

    def test_broader_state_coverage(self):
        from tennisrl.env.state import sample_state,validate_state
        f=jax.jit(lambda k:sample_state(k,self.profiles,self.world,coverage=1))
        heights=[]
        for i in range(32):
            s=f(jax.random.key(i))
            validate_state(s,self.profiles,self.world)
            heights.append(float(s.ball[2]))
        self.assertLess(min(heights),.75)
        self.assertGreater(max(heights),2.1)
