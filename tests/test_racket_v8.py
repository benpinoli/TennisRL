import unittest
import numpy as np
import jax
import jax.numpy as jnp
from tennisrl.env.action import Action, lateral_error_multiplier
from tennisrl.env.rally import prepare_attempt
from tennisrl.env.state import World, stack_profiles, sample_state
from tennisrl.players.profiles import default_profile
from tools.hypothesis_probe import controlled


class LateralCovarianceTests(unittest.TestCase):
    def test_axis_specific_pace_penalty(self):
        for p in (.22,.95):
            d=.271+.35*p*p
            expected=.37*(1+.271+.05*p*p)
            self.assertAlmostEqual(float(lateral_error_multiplier(d,d,p,1+d,1)),expected,places=6)
            self.assertAlmostEqual(float(lateral_error_multiplier(d,d,p,1+d,0)),1+d,places=6)
        # Keep difficulty clipping independent in the lateral axis.
        self.assertAlmostEqual(float(lateral_error_multiplier(4.,3.,.95,4.,1)),.37*4.,places=6)

    def test_only_lateral_target_changes_and_zero_noise_identical(self):
        pair=stack_profiles(default_profile(),default_profile())
        state=sample_state(jax.random.key(42),pair,World(),0.,0.)
        state=controlled(state._replace(hitter=jnp.int32(0)),pair,.62,.65,0)
        action=Action(jnp.array([10.4,3.35]),.95,jnp.array([0.,.4,0.]),jnp.int32(0),jnp.array([-10.5,0.]))
        fn=jax.jit(prepare_attempt)
        key=jax.random.key(91)
        old=fn(key,state,action,pair,World(lateral_noise_model=0))[1]
        new=fn(key,state,action,pair,World(lateral_noise_model=1))[1]
        np.testing.assert_equal(np.asarray(old.sampled_target[0]),np.asarray(new.sampled_target[0]))
        np.testing.assert_equal(np.asarray(old.difficulty),np.asarray(new.difficulty))
        np.testing.assert_equal(np.asarray(old.failure_prob),np.asarray(new.failure_prob))
        ratio=.37*(1+float(old.difficulty)-.30*.95**2)/(1+float(old.difficulty))
        np.testing.assert_allclose(float(new.sampled_target[1]-action.target[1]),float(old.sampled_target[1]-action.target[1])*ratio,atol=6e-7)
        self.assertLessEqual(float(new.racket_speed),float(new.racket_limit)+1e-3)
        old0=fn(key,state,action,pair,World(noise_scale=0.,lateral_noise_model=0))[1]
        new0=fn(key,state,action,pair,World(noise_scale=0.,lateral_noise_model=1))[1]
        for x,y in zip(jax.tree.leaves(old0),jax.tree.leaves(new0)):
            np.testing.assert_array_equal(np.asarray(x),np.asarray(y))


if __name__ == "__main__":
    unittest.main()
