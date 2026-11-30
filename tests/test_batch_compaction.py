import unittest
import numpy as np
import jax
import jax.numpy as jnp
from tennisrl.env.rally import batch_step,batch_step_grouped,batch_step_staged
from tennisrl.env.state import World,stack_profiles,sample_state
from tennisrl.players.profiles import default_profile
from tennisrl.policies import grid

class ActiveCompactionTests(unittest.TestCase):
    def test_terminal_group_order_and_active_choices(self):
        n=8;p=default_profile();pair=stack_profiles(p,p);ps=jax.tree.map(lambda x:jnp.repeat(x[None],n,axis=0),pair);world=World(noise_scale=0.);keys=jax.random.split(jax.random.key(17),n)
        states=jax.vmap(lambda k,pr:sample_state(k,pr,world))(keys,ps)
        # Deliberately interleave finished and active items; sorted chunking
        # must restore original order and preserve terminal states.
        done=jnp.array([True,False,True,True,False,True,True,True]);states=states._replace(done=done,winner=jnp.where(done,0,states.winner))
        actions=jax.vmap(grid.decode)(jnp.tile(jnp.array([2,2,1,1,0,2,1]),(n,1)),states,ps)
        a,i=batch_step(keys,states,actions,ps,world)
        for backend in (batch_step_grouped,batch_step_staged):
            with self.subTest(backend=backend.__name__):
                b,j=backend(keys,states,actions,ps,world,2)
                for x,y in zip(jax.tree.leaves(states),jax.tree.leaves(b)):
                    np.testing.assert_array_equal(np.asarray(x)[np.asarray(done)],np.asarray(y)[np.asarray(done)])
                np.testing.assert_array_equal(a.winner,b.winner);np.testing.assert_array_equal(a.reason,b.reason);np.testing.assert_array_equal(i.launched,j.launched)
                np.testing.assert_allclose(i.launch,j.launch,rtol=1e-4,atol=1e-4)
