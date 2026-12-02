from __future__ import annotations

import unittest

from analysis.analyze_jev_pilot import (
    average_ranks,
    binary_probability_agreement,
    continuous_agreement,
    pearson,
    rounded_score,
    spearman,
)


class JevAnalysisTest(unittest.TestCase):
    def test_correlations_and_tied_ranks(self) -> None:
        self.assertAlmostEqual(pearson([1, 2, 3], [2, 4, 6]), 1.0)
        self.assertAlmostEqual(spearman([10, 20, 20, 40], [1, 2, 2, 4]), 1.0)
        self.assertEqual(average_ranks([10, 20, 20, 40]), [1.0, 2.5, 2.5, 4.0])
        self.assertIsNone(pearson([1, 1], [2, 3]))

    def test_continuous_agreement(self) -> None:
        report = continuous_agreement([1.4, 2.6, 4.0], [1.0, 3.0, 3.0])
        self.assertEqual(report["n"], 3)
        self.assertAlmostEqual(report["mean_absolute_difference"], 0.6)
        self.assertAlmostEqual(report["rounded_exact_agreement"], 2 / 3)
        self.assertEqual(report["within_one_point_agreement"], 1.0)
        self.assertEqual(rounded_score(2.5), 3)

    def test_binary_probability_agreement(self) -> None:
        report = binary_probability_agreement(
            [0.9, 0.2, 0.7, 0.1], [True, False, False, False]
        )
        self.assertEqual(report["n"], 4)
        self.assertEqual(report["threshold_0_5_agreement"], 0.75)
        self.assertEqual(report["sensitivity_at_0_5"], 1.0)
        self.assertAlmostEqual(report["specificity_at_0_5"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
