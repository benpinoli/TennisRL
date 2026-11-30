import unittest
import numpy as np
from tennisrl.players import split_step as s
from tennisrl.players.profiles import default_profile
from tennisrl.players.movement import advance

class FootPlant(unittest.TestCase):
    def test_extra_impulse_order_and_budget(self):
        b=default_profile().body
        budgets=[s.extra_drive_impulse(b,12.5,mu*9.81,.14,np) for mu in (.85,.68,.58)]
        self.assertGreater(budgets[0],budgets[1]);self.assertGreater(budgets[1],budgets[2]);self.assertAlmostEqual(budgets[0],.741,delta=.02)
        self.assertEqual(s.extra_drive_impulse(b,12.5,8.34,.5,np),0.)
    def test_directed_impulse(self):
        for v,d in [(np.array([1.,2.]),np.array([1.,0.])),(np.array([7.5,0.]),np.array([1.,0.])),(np.zeros(2),np.zeros(2))]:
            after=s.directed_impulse(v,d,.74,7.6,np)
            self.assertLessEqual(np.linalg.norm(after-v),.74+1e-8)
            self.assertLessEqual(np.linalg.norm(after),7.6+1e-8)
    def test_braking_budget(self):
        b=default_profile().body
        for mu in (.85,.68,.58):
            cap,jump=s.braking_plant(b,12.5,mu*9.81,np)
            self.assertLessEqual(cap*s.PLANT_S+jump,min(12.5,mu*9.81*1.5)*s.PLANT_S+1e-8)
            v=np.array([3.,4.]);after=s.brake_impulse(v,jump,np)
            self.assertLessEqual(np.linalg.norm(after),np.linalg.norm(v));self.assertLessEqual(np.linalg.norm(after-v),jump+1e-8)
        np.testing.assert_array_equal(s.brake_impulse(np.array([.1,0.]),1.,np),np.zeros(2))
    def test_braking_cap(self):
        b=default_profile();pos=np.zeros(2);vel=np.array([5.,0.])
        p,v,_=advance(pos,vel,pos,.01,b.body,np.zeros(4),np,b.fatigue,brake_cap=3.)
        self.assertLessEqual(np.linalg.norm(v-vel),.0300001)
if __name__=='__main__':unittest.main()
