import unittest
import numpy as np
import jax
import jax.numpy as jnp
from tennisrl.players import joint_impact as ji,contact_witness as cw,articulated_chain as chain,contact_map as cm
from tennisrl.players.profiles import default_profile

class ContactWitnessTests(unittest.TestCase):
    def test_impact_restitution_cone_energy(self):
        rng=np.random.default_rng(6)
        for _ in range(60):
            A=rng.normal(size=(3,3));W=A@A.T+np.eye(3);n=rng.normal(size=3);n/=np.linalg.norm(n)
            u=rng.normal(size=3);u+=n*(abs(u@n)+2-u@n)
            J,ok=ji.impulse_solve(u,n,W,.78,.6,np)
            self.assertTrue(ok);self.assertGreater(J@n,0)
            self.assertLessEqual(np.linalg.norm(J-(J@n)*n),.6*(J@n)+1e-6)
            self.assertAlmostEqual((u-W@J)@n,-.78*(u@n),places=5)
            self.assertLessEqual(.5*J@W@J-u@J,1e-6)
        J,ok=ji.impulse_solve(-n,n,W,.78,.6,np);self.assertFalse(ok);np.testing.assert_array_equal(J,np.zeros(3))
    def test_fk_clearance_parity(self):
        b=default_profile().body;lo,hi,_,_=chain.bounds(b);rng=np.random.default_rng(11)
        for _ in range(12):
            q=rng.uniform(lo,hi);p=chain.pose(q,b,-1);r=ji.pose(jnp.array(q),b)
            np.testing.assert_allclose(p['head'],r[5],atol=2e-6)
            self.assertAlmostEqual(cw.clearance(q,b,-1),float(ji.clearance(jnp.array(q),b)),delta=3e-6)
    def test_mobility_and_contact_patch(self):
        b=default_profile().body;lo,hi,_,_=chain.bounds(b);q=(lo+hi)/2
        M,Minv,J,A,g=cw.mobility(q,b)
        self.assertGreater(np.linalg.eigvalsh(M).min(),0)
        np.testing.assert_allclose(M@Minv,np.eye(12),atol=1e-8)
        p=np.array([.65,0.,1.]);n=np.array([1.,0.,0.])
        self.assertTrue(cm.inside(p,n,p));self.assertTrue(cm.inside(p,n,p+[0.,.04,0.]))
        self.assertFalse(cm.inside(p,n,p+[.08,0.,0.]));self.assertFalse(cm.inside(p,n,p+[0.,.08,0.]))
    def test_numpy_jax_impulse_parity(self):
        W=np.array([[5.,.9,.2],[.9,3.,.7],[.2,.7,4.]])
        u=np.array([5.,2.,-1.]);n=np.array([1.,0.,0.])
        a,ok=ji.impulse_solve(u,n,W,.78,.6,np);b,good=jax.jit(lambda u,n,w:ji.impulse_solve(u,n,w,.78,.6,jnp))(u,n,W)
        self.assertEqual(bool(ok),bool(good));np.testing.assert_allclose(a,b,atol=1e-5)
if __name__=='__main__':unittest.main()
