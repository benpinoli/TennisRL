import unittest
import numpy as np
import jax
import jax.numpy as jnp
from tennisrl.players import strike_zone,racket
from tennisrl.players.profiles import default_profile,Stroke
from tennisrl.env.action import Action,execute
from tennisrl.physics import Ball,Atmosphere

class HeightTests(unittest.TestCase):
    def test_drive_height_is_not_overhead_envelope(self):
        p=default_profile();b=p.body;z=b.height+.45
        self.assertFalse(strike_zone.height_eligible(z,b,Stroke.FOREHAND))
        self.assertFalse(strike_zone.height_eligible(z,b,Stroke.BACKHAND))
        self.assertTrue(strike_zone.height_eligible(z,b,Stroke.OVERHEAD))
        self.assertTrue(strike_zone.height_eligible(z,b,Stroke.VOLLEY))
        self.assertTrue(strike_zone.height_eligible(.9*b.height,b,Stroke.FOREHAND))
        _,_,_,valid,kinds=strike_zone.options(z,b,np.zeros(4),1,0,1,np,p.fatigue)
        self.assertFalse(np.any(valid & ((kinds==0)|(kinds==1))))
        self.assertTrue(np.any(valid & (kinds==7)))
    def test_high_forehand_rejected_not_clipped(self):
        p=default_profile();b=p.body;z=b.height+.45;pos=jnp.array([-4.,0.]);offs,*_=strike_zone.geometry(z,b,np.zeros(4),1,0,np,p.fatigue)
        xyz=jnp.array([pos[0]+offs[0,0],offs[0,1],z]);incoming=jnp.concatenate((xyz,jnp.array([-19.,0.,-1.,0.,-200.,0.])))
        a=Action(jnp.array([8.2,0.]),.95,jnp.zeros(3),jnp.int32(0),jnp.array([-10.,0.]))
        e=jax.jit(execute)(jax.random.key(1),a,incoming,pos,jnp.zeros(2),jnp.zeros(4),0.,p,0,1,Ball(),Atmosphere(),0.,.65,racket.ready_pose(b,jnp),1)
        self.assertTrue(e.missed)

class ArticulatedPathTests(unittest.TestCase):
    def test_reconstructed_arc_endpoint_and_links(self):
        from tennisrl.players import joint_path
        b=default_profile().body;contact=np.array([.55,-.95,1.15]);v=np.array([9.,0.,1.]);n=np.array([1.,0.,0.]);x=joint_path.trajectory(contact,v,b,np.zeros(4),.4,1.,-1,n,.65,0.,variant=2)
        self.assertEqual(x['status'],'audited');self.assertEqual(x['samples'],41)
        self.assertLess(x['head_endpoint_error_m'],1e-8)
        path=x['path'];times=np.array(path['time_s']);self.assertTrue(np.all(np.diff(times)>0))
        wrist=np.array(path['wrist_m']);head=np.array(path['head_m']);face=np.array(path['face_normal']);shaft=head-wrist
        np.testing.assert_allclose(np.linalg.norm(shaft,axis=1),b.racket_reach,atol=1e-6)
        np.testing.assert_allclose(np.sum(shaft*face,axis=1),0.,atol=1e-6)
        self.assertLessEqual(x['peak_rate_rad_s']['torso'],4.5+1e-6)

    def test_forward_chain_rigid_links_and_jacobian(self):
        from tennisrl.players import articulated_chain as chain
        b=default_profile().body;lo,hi,rates,trunk=chain.bounds(b);q=(lo+hi)/2;q[5]=-.8;q[8]=.6;q[10]=-.5
        p=chain.pose(q,b,-1);arm=(b.wingspan-b.shoulder_width)/2*(1+b.arm_asymmetry)
        self.assertAlmostEqual(np.linalg.norm(p['elbow']-p['shoulder']),.48*arm,places=7)
        self.assertAlmostEqual(np.linalg.norm(p['wrist']-p['elbow']),.52*arm,places=7)
        shaft=p['head']-p['wrist'];self.assertAlmostEqual(np.linalg.norm(shaft),b.racket_reach,places=7);self.assertAlmostEqual(np.dot(shaft,p['face']),0.,places=7)
        dq=np.linspace(-1.,1.,len(q));eps=1e-5;derivative=(chain.pose(q+eps*dq,b,-1)['head']-chain.pose(q-eps*dq,b,-1)['head'])/(2*eps)
        np.testing.assert_allclose(chain.jacobian(q,b,-1)@dq,derivative,atol=1e-6)
