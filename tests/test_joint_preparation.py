import unittest
import numpy as np
from tennisrl.players import joint_preparation as jp

class JointPreparationTests(unittest.TestCase):
    def test_derivatives_and_boundary_conditions(self):
        rng=np.random.default_rng(7);qr=rng.normal(size=12);q=rng.normal(size=12);dq=rng.normal(size=12);T=.31
        Q,V,D=jp.direct_path(qr,q,dq,T,2001);dt=T/2000
        np.testing.assert_allclose(Q[0],qr,atol=1e-10);np.testing.assert_allclose(Q[-1],q,atol=1e-10)
        np.testing.assert_allclose(V[0],0,atol=1e-10);np.testing.assert_allclose(V[-1],dq,atol=1e-10)
        np.testing.assert_allclose(D[[0,-1]],0,atol=1e-10)
        np.testing.assert_allclose((Q[2:]-Q[:-2])/(2*dt),V[1:-1],atol=.0002)
        np.testing.assert_allclose((V[2:]-V[:-2])/(2*dt),D[1:-1],atol=.002)
    def test_staged_boundary_and_endpoint_velocity(self):
        rng=np.random.default_rng(9);qr=rng.normal(size=12);q=rng.normal(size=12);dq=rng.normal(size=12);n=51
        Q,V,D=jp.staged_path(qr,q,dq,.32,n)
        np.testing.assert_allclose(Q[[0,-1]],np.stack((qr,q)),atol=1e-10)
        np.testing.assert_allclose(V[0],0,atol=1e-10);np.testing.assert_allclose(V[-1],dq,atol=1e-10)
        np.testing.assert_allclose(Q[n-1],Q[n],atol=1e-10);np.testing.assert_allclose(V[n-1],V[n],atol=1e-10)
    def test_fatigue_load_endpoint_bound(self):
        # With time scaling c, demand / capacity is |c*d+g/c|.
        rng=np.random.default_rng(2)
        for _ in range(20):
            d=rng.normal(size=12);g=rng.normal(size=12);c=.6+.4*rng.random()
            ratio=lambda t:abs(t*d+g/t)
            maximum=np.maximum(ratio(c),ratio(1))
            self.assertTrue(np.all(np.stack([ratio(t) for t in np.linspace(c,1,101)])<=maximum+1e-10))
if __name__=='__main__':unittest.main()
