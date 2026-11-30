import unittest
import numpy as np
import jax
import jax.numpy as jnp
from tennisrl.training import controller as c,ppo

class ControllerPolicy(unittest.TestCase):
    def test_intents(self):
        self.assertEqual(len(set(c.LABELS)),19)
        self.assertEqual(c.LABELS[0],"v10_default")
        self.assertEqual(c.LABELS[18],"late_retreat_backhand_run_through")
    def test_terminal_reward_learns(self):
        p=c.initialize(4);x=jnp.ones((2,4));a=jnp.array([[1],[2]])
        lp=jax.nn.log_softmax(c.forward(p,x)[0],axis=-1)
        d=ppo.Dataset(x,a,lp[jnp.arange(2),a[:,0]],jnp.array([1.,-1.]),jnp.array([1.,-1.]),jnp.ones(2))
        q,_,stats=c.update(p,ppo.adam_init(p),d)
        after=jax.nn.log_softmax(c.forward(q,x)[0],axis=-1)
        self.assertGreater(float(after[0,1]),float(lp[0,1]))
        self.assertLess(float(after[1,2]),float(lp[1,2]))
        self.assertTrue(np.isfinite(float(stats["policy_loss"])))

if __name__=='__main__':unittest.main()
