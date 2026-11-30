import unittest
import numpy as np
from tennisrl.players import split_step
from tennisrl.players.capabilities import Player
from tennisrl.players.movement import advance

class FirstStrideTests(unittest.TestCase):
    def test_active_drive_integral_and_unchanged_landing(self):
        t=np.linspace(0,.6,6001);q=split_step.stride_drive(t)
        area=float(np.trapezoid(q,t))
        self.assertAlmostEqual(area,.178,places=6)
        self.assertAlmostEqual(float(split_step.stride_integral(1.)),area,places=6)
        self.assertEqual(q[0],0.)
        self.assertAlmostEqual(q.max(),1.)
        self.assertEqual(float(split_step.stride_drive(.42)),0.)
        self.assertAlmostEqual(split_step.EXCESS_NORMAL_PEAK*split_step.pulse_integral(1.),split_step.LANDING_S/2,places=6)

    def test_peak_and_motor_latency_not_increased(self):
        for time in np.linspace(0,.5,200):
            drive,normal=split_step.mean_drive(time,time+.002,4)
            self.assertTrue(0<=drive<=1)
            self.assertTrue(0<=normal<=split_step.EXCESS_NORMAL_PEAK+1e-8)
        self.assertEqual(split_step.motor_wait(.22,0.,1),split_step.motor_wait(.22,0.,4))
        self.assertEqual(split_step.shared_peak(78.,np.zeros(4)),12.5)

    def test_legacy_drive_unchanged(self):
        for t in np.linspace(0,.5,30):
            p=split_step.mean_pulse(t,t+.003)
            d,n=split_step.mean_drive(t,t+.003,1)
            self.assertAlmostEqual(float(d),float(p))
            self.assertAlmostEqual(float(n),float(p)*split_step.EXCESS_NORMAL_PEAK)
        b=Player();a1,b1=split_step.force_limits(b,12.5,0.,.85*9.80665,normal_excess=0.)
        self.assertEqual(a1,b.acceleration);self.assertEqual(b1,b.braking)

    def test_integrated_first_stride_from_rest_and_finite_velocity(self):
        b=Player();target=np.array([12.,0.]);fat=np.zeros(4);dt=1/360
        distances=[];speeds=[]
        for mode in (1,4):
            x=np.zeros(2);v=np.zeros(2)
            for i in range(180):
                t=i*dt
                if t<split_step.LANDING_S:continue
                d,e=split_step.mean_drive(t,t+dt,mode)
                cap=.85*9.80665*(1+e)
                x2,v2,_=advance(x,v,target,dt,b,fat,np,None,d,12.5,cap)
                self.assertLessEqual(np.linalg.norm(v2-v),12.5*dt+1e-10)
                self.assertLessEqual(np.linalg.norm(v2),b.max_speed+1e-10)
                x,v=x2,v2
            distances.append(x[0]);speeds.append(v[0])
        self.assertGreater(distances[1],distances[0])
        self.assertGreater(speeds[1],speeds[0])
        print('from rest, x and v at 0.5s:',distances,speeds)

if __name__=='__main__': unittest.main()
