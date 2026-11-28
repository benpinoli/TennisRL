import unittest
import math
import numpy as np
from tennisrl.physics import Ball, Atmosphere, Court, Surface, HARD, CLAY, GRASS, Event
from tennisrl.physics import flight, shot, bounce, make_state
from tennisrl.physics.core import derivative, in_bounds, rk4
from tennisrl.players import Player, can_contact, contact_envelope, reachable_distance


class PhysicsTests(unittest.TestCase):
    def test_vacuum_trajectory(self):
        ball = Ball()
        air = Atmosphere(density=0.)
        state = make_state([-10., 0., 2.], [15., 0., 3.])
        result = flight(state, ball, air, dt=1/480)
        t = (3 + math.sqrt(9 + 2*air.gravity*(2-ball.radius))) / air.gravity
        self.assertEqual(result.event, Event.GROUND)
        self.assertAlmostEqual(result.time, t, places=5)
        self.assertAlmostEqual(result.state[0], -10+15*t, places=4)
        self.assertAlmostEqual(result.state[2], ball.radius)

    def test_spin_directions_and_drag(self):
        ball, air = Ball(), Atmosphere()
        flat = make_state([0, 0, 2], [25, 0, 0])
        top = make_state([0, 0, 2], [25, 0, 0], [0, 2500, 0])
        back = make_state([0, 0, 2], [25, 0, 0], [0, -2500, 0])
        side = make_state([0, 0, 2], [25, 0, 0], [0, 0, 2500])
        flat_d = derivative(flat, ball, air, np)
        self.assertLess(flat_d[3], 0)
        self.assertLess(derivative(top, ball, air, np)[5], flat_d[5])
        self.assertGreater(derivative(back, ball, air, np)[5], flat_d[5])
        self.assertGreater(derivative(side, ball, air, np)[4], 0)
        self.assertLess(derivative(top, ball, air, np)[7], 0)
        self.assertLess(abs(derivative(flat, ball, air._replace(wind=(10,0,0)), np)[3]), abs(flat_d[3]))

    def test_quadratic_air_drag_matches_analytic_speed_decay(self):
        ball = Ball()
        air = Atmosphere(gravity=0)
        state = make_state([-10,0,2],[35,0,0])
        duration = .75
        dt = duration / 180
        for _ in range(180):
            state = rk4(state,dt,ball,air,np)
        k = .5*air.density*ball.drag*np.pi*ball.radius**2/ball.mass
        expected = 35 / (1 + k*35*duration)
        self.assertAlmostEqual(state[3],expected,places=7)
        self.assertLess(state[3],35)
        self.assertGreater(state[0], -10)

    def test_topspin_changes_landing(self):
        results = [flight(make_state([-8,0,2], [22,0,5], [0,rpm,0]))
                   for rpm in (-2000,0,2000)]
        self.assertTrue(all(r.event == Event.GROUND for r in results))
        self.assertGreater(results[0].state[0], results[1].state[0])
        self.assertGreater(results[1].state[0], results[2].state[0])

    def test_net_and_line_calls(self):
        low = flight(make_state([-4, 0, .45], [20,0,0]))
        self.assertEqual(low.event, Event.NET)
        self.assertEqual(low.state[0], 0)
        around = flight(make_state([-4, 6, .8], [20,0,0]))
        self.assertEqual(around.event, Event.GROUND)
        court = Court()
        self.assertTrue(in_bounds([court.half_length,court.half_width,0],1,court,np))
        self.assertFalse(in_bounds([court.half_length+.001,0,0],1,court,np))
        self.assertFalse(in_bounds([-1,0,0],1,court,np))
        self.assertTrue(in_bounds([6.4,4.115,0],1,court,np,1))
        self.assertFalse(in_bounds([6.41,1,0],1,court,np,1))
        self.assertFalse(in_bounds([1,-1,0],1,court,np,1))

    def test_bounce_loss_spin_transfer_and_surfaces(self):
        ball = Ball()
        s = make_state([4,0,ball.radius], [20,2,-7])
        self.assertAlmostEqual(bounce(s, surface=HARD)[5], 7*HARD.restitution)
        outputs = [bounce(s, surface=surface) for surface in (HARD, CLAY, GRASS)]
        self.assertTrue(all(np.linalg.norm(o[3:6]) < np.linalg.norm(s[3:6]) for o in outputs))
        self.assertTrue(all(o[7] > 0 for o in outputs))
        self.assertGreater(outputs[1][5], outputs[2][5])
        top = make_state([4,0,ball.radius],[20,0,-7],[0,4000,0])
        back = make_state([4,0,ball.radius],[20,0,-7],[0,-4000,0])
        self.assertGreater(bounce(top)[3], bounce(back)[3])
        def energy(state):
            return .5*ball.mass*(np.dot(state[3:6],state[3:6]) +
                ball.inertia_ratio*ball.radius**2*np.dot(state[6:],state[6:]))
        rng = np.random.default_rng(9)
        for _ in range(100):
            state = np.r_[4.,0.,ball.radius,rng.normal(0,20,2),-rng.uniform(.1,20),rng.normal(0,400,3)]
            for surface in (HARD,CLAY,GRASS):
                self.assertLessEqual(energy(bounce(state,surface=surface)),energy(state)+1e-9)

    def test_bounce_then_second_ground(self):
        result = shot(make_state([-8,0,2],[18,0,3],[0,1200,0]),1)
        self.assertTrue(result.in_bounds)
        self.assertEqual(result.first.event,Event.GROUND)
        self.assertEqual(result.second.event,Event.GROUND)
        self.assertGreater(result.second.time,0)

    def test_timestep_convergence(self):
        state = make_state([-9,1,2],[24,-1,5],[100,2000,300])
        coarse = flight(state,dt=1/120)
        fine = flight(state,dt=1/960,max_steps=8000)
        self.assertEqual(coarse.event,fine.event)
        np.testing.assert_allclose(coarse.state[:3],fine.state[:3],atol=.004)
        self.assertLess(abs(coarse.time-fine.time),.0005)

    def test_player_height_and_reach(self):
        short = Player(height=1.65,wingspan=1.65)
        tall = Player(height=2.00,wingspan=2.05)
        self.assertLess(contact_envelope(short)[1],contact_envelope(tall)[1])
        self.assertFalse(can_contact([0,0],[0,0,3.3],.2,short))
        self.assertTrue(can_contact([0,0],[0,0,3.3],.2,tall))
        self.assertGreater(reachable_distance(2,tall),reachable_distance(.5,tall))
        self.assertEqual(reachable_distance(.1,short),0)

    def test_air_density(self):
        self.assertLess(Atmosphere.from_conditions(15,2000).density,Atmosphere.from_conditions().density)
        self.assertLess(Atmosphere.from_conditions(30).density,Atmosphere.from_conditions(0).density)
