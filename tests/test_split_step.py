import unittest
import numpy as np
from tennisrl.players import split_step
from tennisrl.players.capabilities import Player
from tennisrl.players.movement import advance

class SharedSplitStepTests(unittest.TestCase):
    def test_shared_normal_force_pulse_integrates_landing_impulse(self):
        t=np.linspace(0.,.6,6001);p=split_step.pulse(t)
        self.assertAlmostEqual(float(p.max()),1.,places=5)
        self.assertAlmostEqual(float(np.trapezoid(p,t)),split_step.PULSE_S/2,places=6)
        self.assertAlmostEqual(split_step.EXCESS_NORMAL_PEAK*split_step.pulse_integral(1.),split_step.LANDING_S/2,places=6)
        self.assertEqual(split_step.pulse(.05),0.)
        self.assertEqual(split_step.pulse(.40),0.)

    def test_mild_mass_and_fatigue_dependency(self):
        f=np.zeros(4)
        self.assertAlmostEqual(split_step.shared_peak(78.,f),12.5)
        self.assertGreater(split_step.shared_peak(60.,f),split_step.shared_peak(100.,f))
        self.assertLess(split_step.shared_peak(100.,f),split_step.shared_peak(78.,f))
        self.assertLess(split_step.shared_peak(78.,np.ones(4)),split_step.shared_peak(78.,f))

    def test_traction_and_no_velocity_teleport(self):
        body=Player();dt=.002;v=np.array([.2,1.]);x=np.zeros(2);target=np.array([2.,-.5]);peak=split_step.shared_peak(body.mass,np.zeros(4))
        for mu in (.4,.85):
            cap=mu*9.80665*(1+split_step.EXCESS_NORMAL_PEAK)
            p,v1,_=advance(x,v,target,dt,body,np.zeros(4),np,None,1.,peak,cap)
            self.assertLessEqual(np.linalg.norm(v1-v),max(body.acceleration,body.braking,min(peak,cap))*dt+1e-9)
            np.testing.assert_allclose(p,x+.5*(v+v1)*dt)

    def test_running_limits_unchanged(self):
        body=Player()
        for mu in (.4,.85):
            a,b=split_step.force_limits(body,12.5,0.,mu*9.80665)
            self.assertEqual(a,body.acceleration);self.assertEqual(b,body.braking)
        a,b=split_step.force_limits(body,12.5,1.,.2*9.80665)
        self.assertEqual(a,body.acceleration);self.assertEqual(b,body.braking)

    def test_motor_clock_separate(self):
        self.assertAlmostEqual(split_step.motor_wait(.22,0.,0),.22)
        self.assertAlmostEqual(split_step.motor_wait(.22,0.,1),.165)
        self.assertAlmostEqual(split_step.motor_wait(.12,0.,1),.14)
        self.assertAlmostEqual(split_step.motor_wait(.20,.3,1),.3)

if __name__=="__main__": unittest.main()
