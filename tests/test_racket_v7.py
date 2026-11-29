import unittest
import numpy as np
import jax
import jax.numpy as jnp
from tennisrl.players import racket,preparation,strike_zone
from tennisrl.players.profiles import default_profile,Stroke
from tennisrl.env.state import World,stack_profiles,sample_state,observe
from tennisrl.env.action import Action,execute
from tennisrl.physics import Ball,Atmosphere
from tennisrl.policies import network,context

class EyeLevelTimingTests(unittest.TestCase):
    def test_reference_curve_and_mirror(self):
        p=default_profile();b=p.body;f=np.zeros(4);origin=racket.ready_pose(b)
        self.assertAlmostEqual(origin[2],.93*b.height);self.assertEqual(origin[1],0.)
        for k,z,hand in [(0,.35,0),(0,1.65,0),(5,1.,0),(5,1.,1),(7,2.25,0)]:
            offsets,_,_,_=strike_zone.geometry(z,b,f,1,0,np,p.fatigue,stroke=k);c=np.r_[offsets[hand],z]
            ref,_=preparation.reference_time(z,b,k,hand==1,np)
            t=racket.stroke_ready_time(origin,c,b,f,p.strokes,k,np,1)
            self.assertAlmostEqual(t,max(float(ref),float(p.strokes.preparation[k])+racket.compact_time(origin,c,racket.stroke_body(b,k),f)),places=6)
            mirror=c*np.array([1.,-1.,1.]);self.assertAlmostEqual(t,racket.stroke_ready_time(origin,mirror,b,f,p.strokes,k,np,-1),places=6)
        self.assertGreater(preparation.reference_time(.35,b,0,False)[0],preparation.reference_time(1.65,b,0,False)[0])
    def test_margin_is_observation_and_policy_feature(self):
        p=default_profile();ps=stack_profiles(p,p);s=sample_state(jax.random.key(70),ps,World(),.0,.0);o=observe(s,ps,s.hitter);v=observe(s._replace(preparation_window=s.preparation_window+.10),ps,s.hitter)
        self.assertEqual(o.shape,(111,));np.testing.assert_allclose(v[101:]-o[101:],.10,atol=1e-6)
        f=context.features(o);g=context.features(v);self.assertEqual(len(f),len(context.FEATURE_NAMES));np.testing.assert_allclose(g[-11:-1]-f[-11:-1],.20,atol=1e-6)
        q=network.initialize_multinomial(jax.random.key(1),111);_,value=network.forward(q,o);self.assertTrue(np.isfinite(value))
    def test_short_prep_is_rejected_at_execution(self):
        p=default_profile();b=p.body;z=1.1;pos=jnp.array([-10.,0.]);o,*_=strike_zone.geometry(z,b,np.zeros(4),1,0,np,p.fatigue)
        xyz=jnp.array([pos[0]+o[0,0],o[0,1],z]);incoming=jnp.concatenate((xyz,jnp.array([-19.,0.,1.,0.,-200.,0.])))
        a=Action(jnp.array([10.4,0.]),.95,jnp.array([0.,.4,0.]),jnp.int32(0),jnp.array([-10.,0.]));origin=racket.ready_pose(b,jnp)
        e=jax.jit(execute)(jax.random.key(1),a,incoming,pos,jnp.zeros(2),jnp.zeros(4),0.,p,0,1,Ball(),Atmosphere(),0.,.25,origin,1)
        self.assertTrue(e.missed);self.assertFalse(e.racket_feasible);self.assertGreater(float(e.racket_preparation),.25)
