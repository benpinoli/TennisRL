import unittest
import numpy as np
try:
    import scipy
except ImportError:
    scipy=None


@unittest.skipIf(scipy is None,"SciPy optional calibration dependency")
class CalibrationTests(unittest.TestCase):
    def test_recover_aerodynamic_coefficients(self):
        from tennisrl.physics import Ball
        from tennisrl.calibration.physics import predict_flight,FlightObservation,fit_flight
        truth=Ball(drag=.62,lift_slope=.94,spin_decay=.17)
        times=np.linspace(.04,.72,12)
        obs=[]
        for spin in ([0,210,0],[0,-210,0],[20,100,130]):
            s=np.array([-8.,0.,1.8,24.,0.,5.,*spin])
            path=predict_flight(s,times,truth)
            obs.append(FlightObservation(s,times,path[:,:3],path[:,3:6],path[:,6:]))
        fitted,diag=fit_flight(obs)
        np.testing.assert_allclose([fitted.drag,fitted.lift_slope,fitted.spin_decay],
                                   [.62,.94,.17],atol=1e-6)
        self.assertEqual(diag["rank"],3)

    def test_recover_bounce_and_identifiability(self):
        from tennisrl.physics import Ball,Surface
        from tennisrl.physics.core import bounce
        from tennisrl.calibration.physics import BounceObservation,fit_surface
        ball=Ball();truth=Surface(.82,.48,.92)
        rng=np.random.default_rng(3)
        obs=[]
        for i in range(12):
            state=np.r_[0.,0.,ball.radius,rng.uniform(12,30),rng.uniform(-6,6),
                        -rng.uniform(2,10),rng.uniform(-200,200,3)]
            obs.append(BounceObservation(state,bounce(state,ball,truth,np)))
        fitted,diag=fit_surface(obs)
        np.testing.assert_allclose(fitted,truth,atol=1e-5)
        self.assertEqual(diag["rank"],3)
        # With no tangential slip and only a vertical bounce, horizontal
        # friction and retention cannot be estimated.
        state=np.r_[0.,0.,ball.radius,0.,0.,-5.,0.,0.,0.]
        _,degenerate=fit_surface([BounceObservation(state,bounce(state,ball,truth,np))])
        self.assertLess(degenerate["rank"],3)
        self.assertIsNone(degenerate["linearized_covariance"])

    def test_sparse_landmarks_with_and_without_observed_spin(self):
        from tennisrl.calibration.sparse_arc import landmarks,SparseArc,reconstruct
        truth=np.array([-8.,.4,1.5,22.,-1.,5.,0.,180.,45.])
        p=landmarks(truth)
        self.assertTrue(p["crossed_net"]);self.assertTrue(p["reached_ground"])
        fit=reconstruct(SparseArc(p["hit"],p["peak"],p["net"],p["bounce"],
                                  p["flight_time"],truth[6:]))
        np.testing.assert_allclose(fit["initial_state"][3:6],truth[3:6],atol=.15)
        np.testing.assert_allclose(fit["initial_state"][6:],truth[6:],atol=3)
        self.assertTrue(fit["spin_observed"])
        weak=reconstruct(SparseArc(p["hit"],p["peak"],p["net"],p["bounce"]))
        self.assertFalse(weak["spin_observed"])
        self.assertFalse(weak["identified"])
