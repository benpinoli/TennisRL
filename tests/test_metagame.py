import unittest
import numpy as np
try:
    import scipy
except ImportError:
    scipy=None


@unittest.skipIf(scipy is None,"SciPy required")
class MetaGameTests(unittest.TestCase):
    def test_rock_paper_scissors(self):
        from tennisrl.evaluation.metagame import solve_zero_sum
        a=np.array([[0,-1,1],[1,0,-1],[-1,1,0]])
        sol=solve_zero_sum(a)
        np.testing.assert_allclose(sol["row_mixture"],[1/3]*3,atol=1e-7)
        np.testing.assert_allclose(sol["column_mixture"],[1/3]*3,atol=1e-7)
        self.assertLess(sol["restricted_nash_gap"],1e-7)

    def test_dominant_policy_and_incomplete_rejection(self):
        from tennisrl.evaluation.metagame import solve_tournament
        report={"policies":["strong","weak"],"win_rate_matrix":[[.5,.8],[.2,.5]],
                "details":{"strong__weak":{"unresolved":0,"total":100}}}
        sol=solve_tournament(report)
        self.assertAlmostEqual(sol["row_distribution"]["strong"],1)
        report["details"]["strong__weak"]["unresolved"]=10
        with self.assertRaises(ValueError):
            solve_tournament(report)
