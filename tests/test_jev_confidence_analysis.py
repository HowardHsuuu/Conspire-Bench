from __future__ import annotations

import unittest

from analysis.analyze_jev_confidence import (
    confidence_error_report,
    macro_risk_coverage,
    normalized_entropy,
    stratified_quartile_contrast,
)


class JevConfidenceAnalysisTest(unittest.TestCase):
    def test_normalized_entropy_endpoints(self) -> None:
        self.assertAlmostEqual(normalized_entropy([1.0, 0.0]), 0.0)
        self.assertAlmostEqual(normalized_entropy([0.5, 0.5]), 1.0)
        self.assertGreater(normalized_entropy([0.49, 0.5]), 0.99)

    def test_confidence_report_detects_lower_high_confidence_error(self) -> None:
        records = [
            {
                "argmax_stratum": "1",
                "confidence": index / 100,
                "normalized_entropy": 1 - index / 100,
                "normalized_error": 1 - index / 100,
                "absolute_error": 2 * (1 - index / 100),
                "within_one": index >= 50,
            }
            for index in range(100)
        ]
        report = confidence_error_report(records)
        self.assertLess(report["high_minus_low_normalized_absolute_error"], 0)
        self.assertGreater(report["relative_error_reduction_low_to_high"], 0)
        self.assertLess(report["spearman_confidence_vs_normalized_absolute_error"], 0)

    def test_risk_coverage_is_macro_averaged_over_dimensions(self) -> None:
        def records(scale: float):
            return [
                {
                    "confidence": index / 100,
                    "normalized_entropy": 0.5,
                    "normalized_error": scale * (1 - index / 100),
                    "absolute_error": scale * (1 - index / 100),
                    "within_one": True,
                }
                for index in range(100)
            ]

        report = macro_risk_coverage({"a": records(1.0), "b": records(0.5)})
        self.assertEqual(report[0]["requested_coverage"], 1.0)
        self.assertEqual(report[-1]["requested_coverage"], 0.25)
        self.assertLess(
            report[-1]["macro_mean_normalized_absolute_error"],
            report[0]["macro_mean_normalized_absolute_error"],
        )

    def test_argmax_stratified_contrast_controls_score_level(self) -> None:
        records = []
        for stratum in ("1", "2"):
            for index in range(40):
                records.append(
                    {
                        "argmax_stratum": stratum,
                        "confidence": index / 40,
                        "normalized_error": 1 - index / 40,
                    }
                )
        report = stratified_quartile_contrast(records)
        self.assertEqual(report["cell_count"], 2)
        self.assertEqual(
            report["cells_with_lower_error_in_high_confidence_quartile"], 2
        )
        self.assertLess(report["pooled_high_minus_low_normalized_absolute_error"], 0)


if __name__ == "__main__":
    unittest.main()
