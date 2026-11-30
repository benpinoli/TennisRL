import unittest
from types import SimpleNamespace
import numpy as np
import jax.numpy as jnp
from tennisrl.training.joint import ActorTrace
from tennisrl.training.ppo import dataset_from

class JointCredit(unittest.TestCase):
    def test_two_actors_share_terminal_reward_only_on_own_turn(self):
        sides=jnp.array([0,1]);final=SimpleNamespace(winner=jnp.array([0,0]))
        z=jnp.zeros((2,2));obs=jnp.zeros((2,2,4));choices=jnp.zeros((2,2,1),jnp.int32)
        hit=jnp.array([[True,False],[False,True]])
        recv=~hit
        for mask in (hit,recv):
            d=dataset_from(final,ActorTrace(obs,choices,z,z,mask),sides)
            self.assertTrue(np.array_equal(np.asarray(d.mask).reshape(2,2),np.asarray(mask)))
            np.testing.assert_array_equal(np.asarray(d.returns).reshape(2,2),[[1.,-1.],[1.,-1.]])
        self.assertFalse(np.any(np.asarray(hit&recv)))
if __name__=='__main__':unittest.main()
