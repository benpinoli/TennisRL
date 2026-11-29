import unittest
import numpy as np
import jax
import jax.numpy as jnp
from tennisrl.players import racket,strike_zone
from tennisrl.players.profiles import default_profile,sample_profile,Stroke
from tennisrl.physics import Ball,Atmosphere,make_state,flight,Event
from tennisrl.physics.core import in_bounds
from tennisrl.env.action import Action,execute
from tennisrl.policies import grid,network


class RacketPhysicsTests(unittest.TestCase):
    def test_passive_collision_energy_and_impulse(self):
        rng=np.random.default_rng(19);b=Ball();body=default_profile().body
        I=b.mass*b.radius**2*b.inertia_ratio;M=body.racket_effective_mass
        energy=lambda v,w,u:.5*b.mass*np.dot(v,v)+.5*I*np.dot(w,w)+.5*M*np.dot(u,u)
        for _ in range(128):
            n=rng.normal(size=3);n/=np.linalg.norm(n)
            v=rng.normal(size=3)*15.;w=rng.normal(size=3)*200.;u=rng.normal(size=3)*13.
            vo,wo,J=racket.oblique_collision(v,w,u,n,b,body)
            np.testing.assert_allclose(b.mass*(vo-v),J,atol=1e-10)
            np.testing.assert_allclose(I*(wo-w),np.cross(-b.radius*n,J),atol=1e-10)
            jn=np.dot(J,n);jt=J-jn*n
            self.assertGreaterEqual(jn,-1e-9);self.assertLessEqual(np.linalg.norm(jt),body.racket_friction*jn+1e-9)
            self.assertLessEqual(energy(vo,wo,u-J/M),energy(v,w,u)+1e-8)

    def test_racket_transfer_and_time(self):
        b=default_profile().body;f=np.zeros(4);origin=racket.ready_pose(b)
        contact=np.array([.55,-1.10,1.15]);direction=np.array([1.,0.,0.])
        t=racket.compact_time(origin,contact,b,f)
        opposite=origin+np.array([0.,.7,0.]);same=origin+np.array([0.,-.7,0.])
        self.assertLess(racket.compact_time(same,contact,b,f),racket.compact_time(opposite,contact,b,f))
        unavailable=racket.swing_capacity(origin,contact,direction,b,f,.02,1.65,1.,-1)
        self.assertFalse(unavailable[3]);self.assertEqual(unavailable[0],0.)
        speeds=[racket.swing_capacity(origin,contact,direction,b,f,x,1.65,1.,-1)[0] for x in (.2,.3,.4,.7)]
        self.assertTrue(np.all(np.diff(speeds)>=-1e-8));self.assertGreater(speeds[-1],25.)
        self.assertLessEqual(speeds[-1],b.racket_max_speed+1e-8)
        self.assertGreater(t,.1)
        np.testing.assert_allclose(racket.recover(opposite,b,f,0.),opposite)
        np.testing.assert_allclose(racket.recover(opposite,b,f,1.),origin)

    def test_height_spin_clearance(self):
        b=default_profile().body
        self.assertGreater(racket.height_spin_factor(.65*b.height,b),racket.height_spin_factor(1.20*b.height,b))
        self.assertGreater(racket.height_spin_factor(.65*b.height,b),racket.height_spin_factor(.05,b))

    def test_prepared_power_forehand_can_legally_reach_upper_80s(self):
        p=sample_profile(np.random.default_rng(2),'big_power',spread=0.)
        b=p.body;ball=Ball();air=Atmosphere();z=b.height*.63
        off,*_=strike_zone.geometry(z,b,np.zeros(4),p.handedness,0,np,p.fatigue)
        pos=jnp.array([-10.2,0.]);xyz=np.r_[np.asarray(pos)+off[0],z]
        incoming=jnp.asarray(make_state(xyz,[-18,0,0],[0,-2000,0]),jnp.float32)
        a=Action(jnp.array([10.4,2.]),jnp.float32(.95),jnp.array([0.,.82,0.]),jnp.int32(Stroke.FOREHAND),jnp.array([-10.,0.]))
        args=(jax.random.key(11),a,incoming,pos,jnp.zeros(2),jnp.zeros(4),0.,p,0,1,ball,air,0.)
        f=jax.jit(execute);origin=racket.ready_pose(b,jnp)
        strong=f(*args,.5,origin,1);blocked=f(*args,.2,origin,1)
        self.assertFalse(strong.missed);self.assertGreater(np.linalg.norm(strong.launch[3:6])*2.23694,85.)
        self.assertLess(np.linalg.norm(strong.launch[3:6])*2.23694,100.)
        self.assertLess(np.linalg.norm(blocked.launch[3:6]),np.linalg.norm(strong.launch[3:6]))
        result=flight(np.asarray(strong.launch));self.assertEqual(result.event,Event.GROUND)
        self.assertTrue(in_bounds(result.state[:3],1,__import__('tennisrl.physics',fromlist=['Court']).Court(),np))
        self.assertLessEqual(float(strong.racket_speed),float(strong.racket_limit)+1e-4)

    def test_joint_policy_logprob(self):
        p=network.initialize_multinomial(jax.random.key(1),101)
        W=jax.random.normal(jax.random.key(2),(grid.N_LOGITS,grid.N_LOGITS))*.4
        x=jnp.linspace(-1,1,grid.N_LOGITS)
        choices,lp,ent=grid.sample_logits(jax.random.key(3),x,False,W)
        calc,e=grid.log_prob(x,choices,W)
        self.assertAlmostEqual(float(lp),float(calc),places=5)
        self.assertAlmostEqual(float(ent),float(e),places=5)
        probs=grid.conditional_logps(x,choices,W)
        for q in probs:self.assertAlmostEqual(float(jnp.exp(q).sum()),1.,places=5)
