import unittest

from tools.compute_budget import estimate


class ComputeBudgetTests(unittest.TestCase):
    def test_single_gpu(self):
        result = estimate(1_000_000_000, 2_000)
        self.assertAlmostEqual(result["campaign_gpu_hours"], 138.8888888889)
        self.assertAlmostEqual(result["campaign_active_wall_hours"], result["campaign_gpu_hours"])

    def test_scaling_and_repeats(self):
        result = estimate(1_000_000_000, 2_000, 4, 0.8, 20, 1.5)
        self.assertAlmostEqual(result["hours_per_run_without_overhead"], 43.4027777778)
        self.assertAlmostEqual(result["campaign_gpu_hours"], 5208.3333333333)

    def test_invalid_arguments(self):
        for kwargs in ({"gpus": 0}, {"efficiency": 1.1}, {"overhead": 0.5}, {"runs": 0}, {"shots_per_sec": float("nan")}, {"gpus": 1.5}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    estimate(**({"shots": 100, "shots_per_sec": 10} | kwargs))


if __name__ == "__main__":
    unittest.main()
