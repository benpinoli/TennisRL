import unittest
import numpy as np
import jax,jax.numpy as jnp
from tennisrl.env.state import World
from tennisrl.env.action import Action,execute
from tennisrl.players import functional,racket
from tennisrl.players.profiles import default_profile

class FunctionalTests(unittest.TestCase):
    def test_front_volume_and_mirror(self):
        p=default_profile();w=World(functional_mode=2);fat=np.zeros(4);pos=np.array([-8.,0.])
        for y in np.linspace(0,-.9,21):
            ball=np.array([-7.45,y,.8,-12,0,0,0,0,0.])
            m,k=functional.matching(w,0,pos,ball,p,fat,1,np)
            self.assertTrue(np.any(m&(k==2)),y)
            mirror=p._replace(handedness=-p.handedness)
            bb=ball.copy();bb[1]*=-1
            z,k2=functional.matching(w,0,pos,bb,mirror,fat,1,np)
            np.testing.assert_array_equal(m,z)
        ball=np.array([-8.2,0,.8,-12,0,0,0,0,0.])
        self.assertFalse(functional.matching(w,0,pos,ball,p,fat,1,np)[0].any())
    def test_coupled_forward_reach(self):
        p=default_profile();w=World(functional_mode=3);fat=np.zeros(4);pos=np.array([-8.,0.])
        front=np.array([-7.16,-.20,1.,-12,0,0,0,0,0.])
        self.assertTrue(functional.stroke_eligible(w,0,pos,front,p,fat,1,2))
        corner=front.copy();corner[1]=-1.35
        self.assertFalse(functional.stroke_eligible(w,0,pos,corner,p,fat,1,2))
        behind=front.copy();behind[0]=-8.1
        self.assertFalse(functional.matching(w,0,pos,behind,p,fat,1,np)[0].any())
        self.assertFalse(functional.stroke_eligible(w,0,pos,front,p,fat,1,5))
        self.assertFalse(functional.stroke_eligible(w,0,pos,front,p,fat,1,1))
        inactive=w._replace(functional_side=1)
        self.assertFalse(functional.matching(inactive,0,pos,front,p,fat,1,np)[0].any())
    def test_quality_and_time(self):
        p=default_profile();b=p.body;tab=p.strokes;origin=racket.ready_pose(b,np)
        center=np.array([.55,0.,1.]);comfort=np.array([.55,-1.,1.])
        self.assertLess(functional.quality(center,b,tab,0,1),functional.quality(comfort,b,tab,0,1))
        self.assertGreater(functional.ready_time(origin,comfort,b,np.zeros(4),tab,0,1),functional.ready_time(origin,comfort,b,np.zeros(4),tab,5,1))
    def test_actual_collision_passive(self):
        p=jax.tree.map(jnp.asarray,default_profile());w=World();pos=jnp.array([-8.,0.]);v=jnp.array([0.,0.]);fat=jnp.zeros(4)
        incoming=jnp.array([-7.45,-.9,1.,-18.,0.,-.4,0.,-120.,0.])
        a=Action(jnp.array([7.,0.]),jnp.float32(.8),jnp.array([0.,.40,0.]),jnp.int32(0),jnp.array([-8.,0.]))
        e=jax.jit(lambda key:execute(key,a,incoming,pos,v,fat,0.,p,0,1,w.ball,w.air,0.,1.,racket.ready_pose(p.body,jnp),1,1,None,False,True))(jax.random.key(4))
        self.assertFalse(e.missed);self.assertLessEqual(float(e.racket_speed),float(e.racket_limit)+1e-5)
        vo,wo,imp=racket.oblique_collision(np.asarray(incoming[3:6]),np.asarray(incoming[6:9]),np.asarray(e.racket_velocity),np.asarray(e.face_normal),w.ball,p.body,np)
        np.testing.assert_allclose(vo,np.asarray(e.launch[3:6]),atol=1e-4);np.testing.assert_allclose(wo,np.asarray(e.launch[6:9]),atol=1e-3)
        M=p.body.racket_effective_mass;I=w.ball.mass*w.ball.radius**2*w.ball.inertia_ratio
        E=lambda x,y,h:.5*w.ball.mass*np.dot(x,x)+.5*I*np.dot(y,y)+.5*M*np.dot(h,h)
        h=np.asarray(e.racket_velocity);self.assertLessEqual(E(vo,wo,h-imp/M),E(np.asarray(incoming[3:6]),np.asarray(incoming[6:9]),h)+1e-4)
if __name__=='__main__':unittest.main()
