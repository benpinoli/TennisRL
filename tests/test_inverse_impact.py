import unittest
import numpy as np
from tennisrl.players import inverse_impact as ii,joint_impact as ji,articulated_chain as ac
from tennisrl.players.profiles import default_profile
from tennisrl.env.state import World
from tennisrl.physics import flight,Event
from tennisrl.physics.core import in_bounds

class InverseImpactTests(unittest.TestCase):
    def test_inverse_sticking_restitution_spin_energy(self):
        rng=np.random.default_rng(10);radius=.0335
        for _ in range(20):
            n=rng.normal(size=3);n/=np.linalg.norm(n);A=rng.normal(size=(3,3));W=A@A.T+np.eye(3)*20
            j=.7*n;vin=rng.normal(size=3)*12;win=rng.normal(size=3)*100
            vr=ii.invert_sticking(vin,win,n,W,j,radius,.76)
            slip=vr-(vin+np.cross(win,-radius*n))
            got,ok=ji.impulse_solve(slip,n,W,.76,.6,np)
            self.assertTrue(ok);np.testing.assert_allclose(got,j,atol=1e-6)
            self.assertAlmostEqual((slip-W@got)@n,-.76*(slip@n),places=6)
            self.assertLessEqual(.5*got@W@got-got@slip,1e-7)
    def test_curve_boundary_and_time_bounds(self):
        b=default_profile().body;lo,hi,rate,trunk=ac.bounds(b);q=(lo+hi)/2;qr=q.copy();qr[5]-=.15
        for mode in ('direct','staged','via'):
            T=.7;c=.8;via=(q+qr)/2
            l,u,tl,tu=ii.linear_bounds(qr,q,T,mode,c,b,via=via)
            dq=(l+u)/2
            self.assertLessEqual(dq[0]+dq[1],tu+1e-6);self.assertGreaterEqual(dq[0]+dq[1],tl-1e-6)
            Q,V,D,g=ii.curve(qr,q,dq,T,mode,c,41,via)
            np.testing.assert_allclose(Q[0],qr,atol=1e-9);np.testing.assert_allclose(V[0],0,atol=1e-9)
            np.testing.assert_allclose(Q[-1],q,atol=1e-9);np.testing.assert_allclose(V[-1],dq,atol=1e-9)
            self.assertTrue(np.all(Q>=lo-1e-7) and np.all(Q<=hi+1e-7) and np.all(abs(V)<=rate*c+1e-7))
    def test_batch_flight_prefilter(self):
        w=World();states=np.array([[-5,0,1,15,0,5,0,0,0],[-5,0,1,15,0,0,0,0,0],[-5,0,1,10,8,6,0,50,0],[-5,0,1,10,0,7,0,50,0]],float)
        actual=[]
        for s in states:
            a=flight(s,w.ball,w.air,w.court);actual.append(a.event==Event.GROUND and in_bounds(a.state[:3],1,w.court,np))
        np.testing.assert_array_equal(ii.batch_flight(states,w,1),actual)
if __name__=='__main__':unittest.main()
