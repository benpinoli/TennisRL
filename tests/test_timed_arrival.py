import unittest
import numpy as np
from tennisrl.players.movement import advance,timed_arrival_speed
from tennisrl.players.profiles import default_profile

class TimedArrival(unittest.TestCase):
    def test_straight_line_analytic(self):
        a,b,vmax=8.,9.5,7.6
        for d,t,v in [(2.,1.2,0.),(3.,1.2,0.),(5.,1.2,0.),(2.,1.,3.)]:
            target=timed_arrival_speed(d,v,t,a,b,vmax)
            ramp=abs(target-v)/(a if target>=v else b)
            self.assertLessEqual(ramp,t+1e-6)
            self.assertAlmostEqual((target+v)*ramp/2+target*(t-ramp),d,places=6)
    def test_bounded_unreachable_and_reverse(self):
        self.assertEqual(timed_arrival_speed(100.,0.,.1,8.,9.5,7.6),7.6)
        self.assertEqual(timed_arrival_speed(.01,7.,.1,8.,9.5,7.6),0.)
        self.assertGreater(timed_arrival_speed(2.,-1.,1.2,8.,9.5,7.6),0.)
    def test_integrated_running_arrival(self):
        profile=default_profile();body=profile.body;fat=np.zeros(4)
        def sim(mode):
            p=np.zeros(2);v=np.zeros(2);dt=1/360;T=1.2
            for i in range(round(T/dt)):
                newp,newv,_=advance(p,v,np.array([2.,0]),dt,body,fat,np,profile.fatigue,
                     run_through=True,time_to_target=(T-i*dt if mode else -1.))
                self.assertLessEqual(np.linalg.norm(newv-v),max(body.acceleration,body.braking)*dt+1e-8)
                p,v=newp,newv
            return p,v
        old,ov=sim(False);new,nv=sim(True)
        self.assertGreater(abs(old[0]-2.),.5)
        self.assertLess(abs(new[0]-2.),.06)
        self.assertGreater(np.linalg.norm(nv),1.)
        print('old/new positions and velocity:',old,ov,new,nv)
    def test_settling_unchanged(self):
        p=default_profile();args=(np.array([0.,0.]),np.array([2.,1.]),np.array([3.,1.]),.01,p.body,np.zeros(4),np,p.fatigue)
        x=advance(*args);y=advance(*args,time_to_target=.5)
        for a,b in zip(x,y):np.testing.assert_array_equal(a,b)
if __name__=='__main__':unittest.main()
