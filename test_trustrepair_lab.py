import unittest
from fractions import Fraction
from trustrepair_lab import (
    relative_vs_pp, max_baseline, grid_mean, ppl_impact,
    ppl_mean_vs_max, lower_is_better, subset_compute_ratio,
    retrain_speedup, z_gain,
)


class TestTrustRepair(unittest.TestCase):
    def test_relative_low_baseline(self):
        r = relative_vs_pp(Fraction(30, 100))
        self.assertEqual(r["relative"], Fraction(363, 1000))
        self.assertEqual(r["relative_pp_gain"], Fraction(63, 1000))

    def test_relative_high_baseline(self):
        r = relative_vs_pp(Fraction(70, 100))
        self.assertEqual(r["relative"], Fraction(847, 1000))
        self.assertEqual(r["error_cut_relative"], Fraction(49, 100))

    def test_error_cut_low(self):
        r = relative_vs_pp(Fraction(30, 100))
        self.assertEqual(r["error_cut_relative"], Fraction(9, 100))

    def test_pp_reading(self):
        r = relative_vs_pp(Fraction(50, 100))
        self.assertEqual(r["pp_reading"], Fraction(71, 100))

    def test_max_baseline(self):
        mb = max_baseline()
        self.assertEqual(mb["relative"], Fraction(100, 121))
        self.assertEqual(mb["pp"], Fraction(79, 100))

    def test_infeasible_above_cap(self):
        self.assertFalse(relative_vs_pp(Fraction(85, 100))["relative_feasible"])
        self.assertFalse(relative_vs_pp(Fraction(80, 100))["pp_feasible"])

    def test_grid_mean_zero_others(self):
        self.assertEqual(grid_mean(6), Fraction(21, 600))
        self.assertEqual(grid_mean(15), Fraction(21, 1500))

    def test_grid_mean_negative_others(self):
        self.assertEqual(grid_mean(9, Fraction(-5, 100)), Fraction(-19, 900))

    def test_ppl_impact(self):
        r = ppl_impact(10)
        self.assertEqual(r["max_new"], Fraction(101, 10))
        self.assertAlmostEqual(r["delta_nll_per_token"], 0.00995, places=5)

    def test_ppl_mean_vs_max(self):
        self.assertEqual(ppl_mean_vs_max(4, Fraction(4, 100)), 0)
        self.assertEqual(ppl_mean_vs_max(4, Fraction(7, 100)),
                         Fraction(-1, 100))

    def test_lower_is_better(self):
        r = lower_is_better(Fraction(60, 100))
        self.assertEqual(r["new"], Fraction(474, 1000))
        r2 = lower_is_better(Fraction(5, 100))
        self.assertEqual(r2["abs_drop"], Fraction(105, 10000))

    def test_subset_and_retrain_ratios(self):
        self.assertEqual(subset_compute_ratio(Fraction(1, 1000),
                                              Fraction(1, 10)), 100)
        self.assertEqual(retrain_speedup(Fraction(1, 10), 100), 1000)

    def test_z_scales_with_n(self):
        self.assertLess(z_gain(Fraction(1, 2), 100), 2)
        self.assertGreater(z_gain(Fraction(1, 2), 1000), 4)


if __name__ == "__main__":
    unittest.main()
