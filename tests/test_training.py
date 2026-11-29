import unittest
import tempfile
from pathlib import Path
import numpy as np
try:
    import jax
    import jax.numpy as jnp
except ImportError:
    jax=None


class StatsTests(unittest.TestCase):
    def test_role_balanced_score_and_unresolved(self):
        from tennisrl.evaluation.statistics import paired_role_score,paired_action_difference
        a=paired_role_score(np.array([0,0,-1,1]),np.array([1,0,1,-1]))
        self.assertEqual(a["wins"],4);self.assertEqual(a["decided"],6)
        self.assertAlmostEqual(a["win_rate"],2/3)
        self.assertEqual(a["unresolved"],2)
        b=paired_action_difference([0,0,1,-1],[1,0,0,0],0)
        self.assertAlmostEqual(b["difference"],0)
        self.assertEqual(b["jointly_decided"],3)


@unittest.skipIf(jax is None,"JAX required")
class TrainingTests(unittest.TestCase):
    def test_only_terminal_winning_rewards(self):
        from types import SimpleNamespace
        from tennisrl.training.ppo import Trace,dataset_from
        from tennisrl.policies.grid import SIZES
        b,t,d=3,2,4
        active=jnp.array([[True,True,True],[True,False,True]])
        actor=jnp.array([[True,True,True],[False,False,True]])
        z=jnp.zeros((t,b))
        trace=Trace(jnp.zeros((t,b,d)),jnp.zeros((t,b,len(SIZES)),jnp.int32),
                    z,z,active,actor,active,active,z.astype(jnp.int32),z,z,z,active,active,z,z.astype(jnp.int32))
        data=dataset_from(SimpleNamespace(winner=jnp.array([0,0,-1])),trace,jnp.array([0,1,0]))
        np.testing.assert_array_equal(data.mask,[1,1,0,0,0,0])
        np.testing.assert_array_equal(data.returns,[1,-1,0,1,-1,0])
        self.assertAlmostEqual(float(data.advantages[0]),1.,places=5)
        self.assertAlmostEqual(float(data.advantages[1]),-1.,places=5)

    def test_compaction_and_update(self):
        from tennisrl.training import ppo
        from tennisrl.policies import network,grid
        params=network.initialize(jax.random.key(0),4,16)
        obs=jnp.array([[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]])
        logits,_=network.forward(params,obs)
        choices=jnp.zeros((4,len(grid.SIZES)),jnp.int32)
        lp,_=grid.log_prob(logits,choices)
        data=ppo.Dataset(obs,choices,lp,jnp.array([1.,-1.,0.,0.]),
                         jnp.array([1.,-1.,0.,0.]),jnp.array([1.,1.,0.,0.]))
        compact=ppo.compact(data,jax.random.key(1),3)
        self.assertEqual(float(compact.mask.sum()),2.)
        opt=ppo.adam_init(params)
        updated,opt,metrics=ppo.update(params,opt,compact,epochs=3)
        self.assertEqual(int(opt.count),3)
        self.assertTrue(all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(updated)))
        self.assertFalse(np.array_equal(updated.actor_w,params.actor_w))
        self.assertEqual(float(metrics["learner_decisions"]),2.)
        skipped,opt2,_=ppo.update(updated,opt,data._replace(mask=jnp.zeros(4)),epochs=2)
        self.assertEqual(int(opt2.count),3)
        np.testing.assert_array_equal(updated.actor_w,skipped.actor_w)

    def test_checkpoint_exact_roundtrip(self):
        from tennisrl.training import ppo,checkpoint
        from tennisrl.policies import network
        key=jax.random.key(4)
        params=network.initialize(key,6,8)
        opt=ppo.adam_init(params)
        bank=network.bank_from(params,3)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"test.npz"
            checkpoint.save(path,params,opt,bank,key,{"update":0})
            a,b,c,d,e=checkpoint.load(path)
            for x,y in zip(jax.tree.leaves((params,opt,bank)),jax.tree.leaves((a,b,c))):
                np.testing.assert_array_equal(x,y)
            np.testing.assert_array_equal(jax.random.key_data(d),jax.random.key_data(key))
            self.assertEqual(e,{"update":0})

    def test_domain_randomization_and_snapshot(self):
        from tennisrl.env.state import World,stack_profiles
        from tennisrl.env.snapshot import read,to_dict,from_dict
        from tennisrl.players.profiles import default_profile
        from tennisrl.training.domain import sample_world
        world,surface=sample_world(jax.random.key(5),World())
        self.assertTrue(.45<=world.ball.drag<=.68)
        self.assertTrue(.65<=world.surface.restitution<=.94)
        self.assertIn(int(surface),[0,1,2])
        profiles=stack_profiles(default_profile(),default_profile())
        state=read("examples/contact_snapshot.json",profiles)
        loaded=from_dict(to_dict(state),profiles)
        for a,b in zip(jax.tree.leaves(state),jax.tree.leaves(loaded)):
            np.testing.assert_array_equal(a,b)

    def test_action_sampling_log_probability(self):
        from tennisrl.policies import grid
        logits=jnp.linspace(-1,1,grid.N_LOGITS)
        action,lp,entropy=grid.sample_logits(jax.random.key(0),logits)
        computed,ent=grid.log_prob(logits,action)
        self.assertAlmostEqual(float(lp),float(computed),places=5)
        self.assertAlmostEqual(float(entropy),float(ent),places=5)
        self.assertTrue(all(0<=a<n for a,n in zip(action,grid.SIZES)))

    def test_explicit_frozen_policy_and_export(self):
        import json
        from tennisrl.training import ppo,checkpoint,opponents
        from tennisrl.policies import network,scripted
        key=jax.random.key(14)
        params=network.initialize(key,6,8)
        with tempfile.TemporaryDirectory() as temp:
            temp=Path(temp);src=temp/"full.npz";dst=temp/"inference.npz"
            checkpoint.save(src,params,ppo.adam_init(params),network.bank_from(params,2),key,{"update":9})
            checkpoint.export_policy(src,dst)
            loaded,meta=checkpoint.load_policy(dst)
            self.assertEqual(meta["artifact_type"],"inference_only")
            for x,y in zip(jax.tree.leaves(params),jax.tree.leaves(loaded)):
                np.testing.assert_array_equal(x,y)
            mix=temp/"mix.json";mix.write_text(json.dumps({"column_distribution":{"safe":.25,"champion":.75}}))
            names,bank,p,fingerprints=opponents.prepare([f"champion={dst}"],mix,params)
            self.assertEqual(names[-1],"champion")
            np.testing.assert_allclose(p,[.25,0,0,0,0,.75])
            self.assertEqual(bank.w1.shape[0],1)
            self.assertEqual(len(fingerprints["champion"]),64)

    def test_value_calibration_metrics(self):
        from tennisrl.evaluation.statistics import calibration_metrics
        exact=calibration_metrics([0.0,1.0],[0,1])
        self.assertEqual(exact["brier"],0.)
        self.assertEqual(exact["calibration_error"],0.)
        self.assertAlmostEqual(calibration_metrics([.5,.5],[0,1])["brier"],.25)
