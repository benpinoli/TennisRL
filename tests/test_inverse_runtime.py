import unittest
import numpy as np
import jax,jax.numpy as jnp
from tennisrl.players import inverse_runtime as rt,contact_witness as cw,articulated_chain as ac
from tennisrl.players.profiles import default_profile

class InverseRuntimeTests(unittest.TestCase):
    def test_analytic_load_matches_finite_difference(self):
        b=default_profile().body;lo,hi,_,_=ac.bounds(b);rng=np.random.default_rng(20);fn=jax.jit(rt.generalized_load)
        for _ in range(5):
            q=lo+.2*(hi-lo)+.6*(hi-lo)*rng.random(12);dq=rng.normal(size=12);ddq=rng.normal(size=12)*5
            ref=cw.generalized_load(q,dq,ddq,b,-1);val=np.asarray(fn(jnp.asarray(q),jnp.asarray(dq),jnp.asarray(ddq),b))
            np.testing.assert_allclose(val,ref,rtol=2e-4,atol=.003)
    def test_rate_solver_box_and_residual(self):
        rng=np.random.default_rng(18)
        for _ in range(10):
            J=rng.normal(size=(3,12));true=rng.uniform(-.7,.7,12);target=J@true;lo=-np.ones(12);hi=np.ones(12)
            x,err=rt.bounded_rates(J,target,np.zeros(12),lo,hi,np.ones(12))
            self.assertTrue(np.all(np.asarray(x)>=lo-1e-6) and np.all(np.asarray(x)<=hi+1e-6));self.assertLess(float(err),.06)
if __name__=='__main__':unittest.main()
