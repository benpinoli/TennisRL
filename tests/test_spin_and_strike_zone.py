import unittest
import numpy as np
import jax
import jax.numpy as jnp
from tennisrl.physics import Ball, Atmosphere, make_state
from tennisrl.physics.core import acceleration_components, topspin_rpm
from tennisrl.players.profiles import default_profile, default_strokes, sample_profile, Stroke
from tennisrl.players.strike_zone import geometry, contact_side
from tennisrl.players.fatigue import effective_body, recover_between_points
from tennisrl.env.action import requested_spin_rpm
from tennisrl.env.state import incoming_spin_prior, World, stack_profiles, sample_state, validate_state
from tennisrl.policies import context, network


class RevisedPhysicsTests(unittest.TestCase):
    def test_pro_spin_reference(self):
        t=default_strokes()
        for stroke,ref,cap in [(Stroke.FOREHAND,2750,4400),(Stroke.BACKHAND,1850,3200)]:
            self.assertAlmostEqual(float(requested_spin_rpm(jnp.array([0,.4,0]),t,stroke)[1]),ref,places=2)
            self.assertAlmostEqual(float(requested_spin_rpm(jnp.array([0,1.,0]),t,stroke)[1]),cap,places=2)
            self.assertLess(float(requested_spin_rpm(jnp.array([0,-.75,0]),t,stroke)[1]),0)
        p=sample_profile(np.random.default_rng(4),'heavy_topspin',spread=0.)
        self.assertAlmostEqual(float(p.strokes.topspin_reference[0]),3217.5,places=1)
        self.assertAlmostEqual(float(p.strokes.topspin_limit[0]),5148.,places=1)

    def test_lift_and_spin_sign(self):
        air=Atmosphere();ball=Ball()
        def g(rpm):
            s=make_state([0,0,1],[25,0,0],[0,rpm,0])
            a,d,l=acceleration_components(s,ball,air,np)
            self.assertAlmostEqual(float(topspin_rpm(s,air,np)),rpm)
            return -(a+d+l)[2]/air.gravity
        self.assertAlmostEqual(g(0),1.)
        self.assertLess(g(-2000),1.)
        self.assertGreater(g(3000),1.8)
        self.assertGreater(g(4000),g(1000))
        s=make_state([0,0,1],[-25,0,0],[0,-3000,0])
        self.assertAlmostEqual(float(topspin_rpm(s,air,np)),3000)

    def test_incoming_mixture(self):
        v=jnp.array([-20.,3.,-1.]);keys=jax.random.split(jax.random.key(0),512)
        w=jax.vmap(lambda k:incoming_spin_prior(k,v))(keys)
        axis=np.array([-3.,-20.]);axis/=np.linalg.norm(axis)
        rpm=np.array(w[:,:2])@axis*60/(2*np.pi)
        self.assertGreater(np.mean(rpm>800),.65)
        self.assertGreater(np.mean(rpm< -800),.06)
        self.assertTrue(np.all(np.abs(rpm)<5200.1))

    def test_two_narrow_zones(self):
        p=default_profile();b=p.body;f=np.zeros(4);origin=np.zeros(2)
        for z in [.034,1.1,b.height+.60]:
            offsets,widths,depth,valid=geometry(z,b,f,1,0,np,p.fatigue)
            self.assertTrue(np.all(valid))
            self.assertAlmostEqual(offsets[0,0],offsets[1,0])
            self.assertGreaterEqual(widths[0],.1524);self.assertLessEqual(widths[0],.3048)
            self.assertLessEqual(widths[1],.1524)
            for hand in range(2):
                self.assertEqual(contact_side(origin,np.r_[offsets[hand],z],b,f,1,0,np,p.fatigue),hand)
            self.assertEqual(contact_side(origin,[offsets[0,0],0,z],b,f,1,0,np,p.fatigue),-1)
            self.assertEqual(contact_side(origin,[-offsets[0,0],offsets[0,1],z],b,f,1,0,np,p.fatigue),-1)
        a,*_=geometry(1.,b,f,1,0,np,p.fatigue)
        c,*_=geometry(1.,b,f,-1,0,np,p.fatigue)
        np.testing.assert_allclose(a[:,1],-c[:,1])
        longer,*_=geometry(1.,b._replace(wingspan=b.wingspan+.15),f,1,0,np,p.fatigue)
        self.assertGreater(abs(longer[0,1]),abs(a[0,1]))
        self.assertFalse(np.any(geometry(b.height+.62,b,f,1,0,np,p.fatigue)[3]))

    def test_sprint_and_recovery(self):
        p=default_profile();tired=np.ones(4)
        self.assertGreater(effective_body(p.body,tired,p.fatigue).max_speed*2.23694,13)
        self.assertTrue(np.all(recover_between_points(tired,25.,p.fatigue)<tired))

    def test_policy_named_features(self):
        p=network.initialize_multinomial(jax.random.key(1),101)
        x=jnp.zeros(101)
        features=context.features(x)
        self.assertEqual(int(features.sum()),len(context.GROUPS)+len(context.INTERACTIONS))
        self.assertEqual(len(features),len(context.BASE_FEATURE_NAMES))
        logits,_=network.forward(p,x)
        np.testing.assert_allclose(logits,0.)
