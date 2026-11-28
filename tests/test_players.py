import unittest
import numpy as np
from tennisrl.players.profiles import default_profile, sample_population, Stroke, ARCHETYPES
from tennisrl.players.fatigue import evolve, stroke_load, effective_body, execution_factors
from tennisrl.players.movement import advance, can_reach


class PlayerModelTests(unittest.TestCase):
    def test_fatigue_dynamics_and_independent_states(self):
        p = default_profile()
        f = np.array([.2,.4,.5,.7])
        hard = evolve(f,1.,600,p.fatigue)
        rest = evolve(f,0.,600,p.fatigue)
        self.assertTrue(np.all(hard>f))
        self.assertTrue(np.all(rest<f))
        legs_only = evolve(f,np.array([1,0,0,0]),600,p.fatigue)
        self.assertGreater(legs_only[0],f[0])
        self.assertLess(legs_only[1],f[1])
        loaded = stroke_load(f,1.3,p.fatigue)
        self.assertTrue(np.all(loaded>f))
        self.assertTrue(np.all(evolve(f,1.,1e9,p.fatigue)<=1))
        np.testing.assert_array_equal(evolve(f,1.,0.,p.fatigue),f)
        tired = effective_body(p.body,f)
        self.assertLess(tired.max_speed,p.body.max_speed)
        self.assertLess(tired.acceleration,p.body.acceleration)
        self.assertGreater(tired.reaction_time,p.body.reaction_time)
        pace,spin,error = execution_factors(f)
        self.assertLess(pace,1);self.assertLess(spin,1);self.assertGreater(error,1)

    def test_movement_bounds_and_braking(self):
        p = default_profile()
        z = np.zeros(4)
        pos,v = np.zeros(2),np.zeros(2)
        dt = .01
        for _ in range(250):
            old=v.copy()
            pos,v,e = advance(pos,v,np.array([20.,0.]),dt,p.body,z)
            self.assertLessEqual(np.linalg.norm(v-old),p.body.acceleration*dt+1e-8)
            self.assertLessEqual(np.linalg.norm(v),p.body.max_speed+1e-8)
            self.assertTrue(0<=e<=1)
        old=v.copy()
        pos,v,_=advance(pos,v,np.array([-20,0]),dt,p.body,z)
        self.assertLess(v[0],old[0])
        self.assertGreater(v[0],0)
        self.assertLessEqual(np.linalg.norm(v-old),p.body.braking*dt+1e-8)

    def test_morphology_and_fatigue_change_contact(self):
        p=default_profile()
        short=p.body._replace(height=1.65,wingspan=1.65)
        tall=p.body._replace(height=2.,wingspan=2.05)
        ball=np.array([0.,0.,3.3])
        self.assertFalse(can_reach(np.zeros(2),ball,short,np.zeros(4)))
        self.assertTrue(can_reach(np.zeros(2),ball,tall,np.zeros(4)))
        self.assertFalse(can_reach(np.zeros(2),np.array([0.,0.,3.45]),tall,np.ones(4)))

    def test_continuous_archetype_population(self):
        labels,profiles=sample_population(42,22)
        self.assertEqual(set(labels),set(ARCHETYPES))
        self.assertGreater(np.std([p.body.height for p in profiles]),.025)
        self.assertGreater(np.std([p.body.max_speed for p in profiles]),.1)
        self.assertTrue(all(p.strokes.max_speed.shape==(len(Stroke),) for p in profiles))
        self.assertGreater(sum(p.strokes.max_speed[Stroke.FOREHAND]!=p.strokes.max_speed[Stroke.BACKHAND] for p in profiles),18)
        self.assertEqual(labels,sample_population(42,22)[0])

    def test_individual_fatigue_response_thresholds(self):
        p=default_profile()
        f=np.full(4,.3)
        adapted=p.fatigue._replace(response_threshold=np.full(4,.4))
        sensitive=p.fatigue._replace(response_sensitivity=np.full(4,1.5))
        regular=effective_body(p.body,f,p.fatigue)
        self.assertAlmostEqual(effective_body(p.body,f,adapted).max_speed,p.body.max_speed)
        self.assertLess(effective_body(p.body,f,sensitive).max_speed,regular.max_speed)
        _,samples=sample_population(5,12,fatigue_response_spread=.25)
        self.assertGreater(np.std([x.fatigue.response_sensitivity[0] for x in samples]),.02)
