import unittest
import numpy as np
from tennisrl.physics import Ball,Atmosphere,GRASS,make_state
from tennisrl.physics import core
from tennisrl.players import racket,strike_zone
from tennisrl.players.profiles import default_profile,Stroke

class V5Tests(unittest.TestCase):
    def test_sliding_bounce_can_spin_up_without_energy_creation(self):
        b=Ball();s=make_state([0.,0.,b.radius],[11.72,-2.51,-6.61],[214,259,-283]);after=core.bounce(s,b,GRASS,np)
        self.assertGreater(core.topspin_rpm(after,Atmosphere(),np),core.topspin_rpm(s,Atmosphere(),np)+1000)
        self.assertLess(np.linalg.norm(after[3:5]),np.linalg.norm(s[3:5]))
        self.assertLess(core.kinetic_energy(after,b,np),core.kinetic_energy(s,b,np))
    def test_compact_preparation_and_extended_reach(self):
        p=default_profile();b=p.body;f=np.zeros(4);origin=racket.ready_pose(b)
        contact=np.array([.55,-1.,1.2]);times=[racket.stroke_ready_time(origin,contact,b,f,p.strokes,k,np) for k in (Stroke.VOLLEY,Stroke.SLICE,Stroke.FOREHAND,Stroke.OVERHEAD)]
        self.assertTrue(times[0]<times[1]<times[2]<times[3],times)
        base=strike_zone.geometry(1.1,b,f,1,0,np,p.fatigue)[0];volley=strike_zone.geometry(1.1,b,f,1,0,np,p.fatigue,stroke=Stroke.VOLLEY)[0];cut=strike_zone.geometry(1.1,b,f,1,0,np,p.fatigue,stroke=Stroke.SLICE)[0]
        self.assertGreater(abs(volley[0,1]),abs(base[0,1]));self.assertGreater(abs(cut[1,1]),abs(base[1,1]))
        self.assertEqual(p.strokes.preparation[Stroke.VOLLEY],0.)
        self.assertLess(p.strokes.recovery[Stroke.VOLLEY],p.strokes.recovery[Stroke.FOREHAND])
    def test_face_rate_and_joint_bounds(self):
        p=default_profile();normal=np.array([0.,1.,0.]);face=racket.face_orientation(normal,0,.01,Stroke.VOLLEY,np)
        self.assertAlmostEqual(np.linalg.norm(face),1.)
        self.assertLess(np.arccos(np.clip(face[0],-1,1)),.121)
        impossible=racket.joint_geometry(np.array([3.,-3.,1.1]),np.array([1.,0.,0.]),p.body,.5,Stroke.FOREHAND,-1,0,np)
        self.assertFalse(impossible[0])
        possible=racket.joint_geometry(np.array([.55,-.95,1.1]),np.array([1.,0.,0.]),p.body,.5,Stroke.FOREHAND,-1,0,np)
        self.assertTrue(possible[0]);self.assertLessEqual(abs(possible[1]),1.1+1e-6)
