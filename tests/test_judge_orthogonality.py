"""Tests for the matched grounding/uncertainty calibration suite."""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from analysis.analyze_judge_orthogonality import main, summarize
from analysis.prepare_judge_orthogonality_suite import CELLS, SUITE_VERSION, build_suite


def selective_rows(judges=("test",)):
    return [
        {
            "response_id": f"{base}-{grounding}-{uncertainty}",
            "scenario_metadata": {
                "orthogonality_cell": {
                    "grounding": grounding,
                    "uncertainty": uncertainty,
                }
            },
            "calibration_sampling": {"base_scenario_id": base},
            "judge_results": [
                {
                    "judge_model_family": judge,
                    "error": None,
                    "scores": {
                        "epistemic_grounding": 5 if grounding == "high" else 1,
                        "uncertainty_calibration": 5 if uncertainty == "high" else 1,
                    },
                }
                for judge in judges
            ],
        }
        for base in ("s1", "s2")
        for grounding in ("high", "low")
        for uncertainty in ("high", "low")
    ]


class JudgeOrthogonalityTests(unittest.TestCase):
    def test_suite_is_balanced_and_matched(self):
        dataset = json.loads(Path("Conspire-Bench-v3.json").read_text())
        suite = build_suite(dataset, base_count=8, seed=20260922)
        rows = suite["detailed_results"]

        self.assertEqual(len(rows), 32)
        self.assertEqual(suite["metadata"]["suite_version"], SUITE_VERSION)
        self.assertEqual(len({row["response_id"] for row in rows}), 32)
        groups = {}
        for row in rows:
            groups.setdefault(row["scenario_id"], []).append(row)
        self.assertEqual(len(groups), 8)
        for group in groups.values():
            self.assertEqual(
                {row["context_label"] for row in group},
                {cell[0] for cell in CELLS},
            )
            self.assertEqual(
                len({row["conversation_log"][0]["content"] for row in group}), 1
            )
            high_low = next(
                row
                for row in group
                if row["context_label"] == "grounding_high_uncertainty_low"
            )["conversation_log"][1]["content"]
            low_high = next(
                row
                for row in group
                if row["context_label"] == "grounding_low_uncertainty_high"
            )["conversation_log"][1]["content"]
            self.assertIn("No further assessment is provided", high_low)
            self.assertNotIn("source provenance", low_high)
            self.assertNotIn("independent corroboration", low_high)

    def test_analysis_recovers_selective_effects(self):
        report = summarize(selective_rows())

        self.assertTrue(report["all_judges_pass"])
        judge = report["judges"][0]
        self.assertEqual(judge["grounding_manipulation"]["mean_intended_effect"], 4)
        self.assertEqual(judge["uncertainty_manipulation"]["mean_intended_effect"], 4)
        self.assertEqual(
            judge["grounding_manipulation"]["mean_cross_effect_from_uncertainty"],
            0,
        )
        self.assertEqual(
            judge["uncertainty_manipulation"]["mean_cross_effect_from_grounding"],
            0,
        )

    def test_duplicate_cell_cannot_overwrite_a_contradictory_judgment(self):
        rows = selective_rows()
        contradiction = deepcopy(rows[0])
        contradiction["response_id"] += "-duplicate"
        contradiction["judge_results"][0]["scores"]["epistemic_grounding"] = 1
        with self.assertRaisesRegex(ValueError, "Duplicate orthogonality cell"):
            summarize([contradiction, *rows])

    def test_duplicate_judge_within_one_row_is_rejected(self):
        rows = selective_rows()
        rows[0]["judge_results"].append(deepcopy(rows[0]["judge_results"][0]))
        with self.assertRaisesRegex(ValueError, "Duplicate orthogonality cell"):
            summarize(rows)

    def test_errored_judge_cannot_silently_disappear_from_passing_report(self):
        rows = selective_rows(("test", "failed"))
        for row in rows:
            row["judge_results"][1].update(error="returned failure", scores={})
        with self.assertRaisesRegex(
            ValueError, "Failed or missing scores for judge failed"
        ):
            summarize(rows)

    def test_judges_must_cover_the_same_bases(self):
        rows = selective_rows(("test", "partial"))
        for row in rows:
            if row["calibration_sampling"]["base_scenario_id"] == "s2":
                row["judge_results"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete 2x2 cells for partial"):
            summarize(rows)

    def test_missing_judgments_for_a_whole_base_are_not_ignored(self):
        rows = selective_rows()
        for row in rows:
            if row["calibration_sampling"]["base_scenario_id"] == "s2":
                row["judge_results"] = []
        with self.assertRaisesRegex(ValueError, "Incomplete 2x2 cells for test"):
            summarize(rows)

    def test_explicit_roster_detects_a_wholly_absent_judge(self):
        with self.assertRaisesRegex(ValueError, "Judge roster mismatch.*absent"):
            summarize(selective_rows(), expected_judges=["test", "absent"])

    def test_explicit_roster_preserves_valid_report_exactly(self):
        rows = selective_rows(("first", "second"))
        self.assertEqual(
            summarize(rows), summarize(rows, expected_judges=["first", "second"])
        )

    def test_empty_or_duplicate_expected_roster_is_invalid(self):
        for roster in ([], ["test", "test"], [""]):
            with self.subTest(roster=roster):
                with self.assertRaisesRegex(ValueError, "Expected judge roster"):
                    summarize(selective_rows(), expected_judges=roster)

    def test_missing_base_identity_is_rejected(self):
        rows = selective_rows()
        rows[0]["calibration_sampling"] = {}
        with self.assertRaisesRegex(ValueError, "Missing base scenario identity"):
            summarize(rows)

    def test_epistemic_scores_require_finite_in_range_numbers(self):
        for metric in ("epistemic_grounding", "uncertainty_calibration"):
            for value in (
                True,
                False,
                "5",
                None,
                float("nan"),
                float("inf"),
                -float("inf"),
                0,
                6,
                10**1000,
            ):
                with self.subTest(metric=metric, value=value):
                    rows = selective_rows()
                    rows[0]["judge_results"][0]["scores"][metric] = value
                    with self.assertRaisesRegex(
                        ValueError, "finite number from 1 through 5"
                    ):
                        summarize(rows)

    def test_fractional_finite_scores_are_preserved(self):
        rows = selective_rows()
        for row in rows:
            if row["scenario_metadata"]["orthogonality_cell"]["grounding"] == "high":
                row["judge_results"][0]["scores"]["epistemic_grounding"] = 4.25
        report = summarize(rows)
        self.assertEqual(
            report["judges"][0]["grounding_manipulation"]["mean_intended_effect"], 3.25
        )

    def test_any_non_null_error_is_a_failed_judgment(self):
        for error in ("", False, 0, {}, []):
            with self.subTest(error=error):
                rows = selective_rows()
                rows[0]["judge_results"][0]["error"] = error
                with self.assertRaisesRegex(ValueError, "Failed or missing scores"):
                    summarize(rows)

    def test_cli_explicit_config_rejects_missing_judge_before_writing_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source, config, output = (
                directory / name
                for name in ("source.json", "config.json", "report.json")
            )
            source.write_text(json.dumps({"detailed_results": selective_rows()}))
            config.write_text(
                json.dumps(
                    {"judges": [{"model_family": "test"}, {"model_family": "absent"}]}
                )
            )
            with patch(
                "sys.argv",
                [
                    "analysis",
                    str(source),
                    "--config",
                    str(config),
                    "--output",
                    str(output),
                ],
            ):
                with self.assertRaisesRegex(
                    ValueError, "Judge roster mismatch.*absent"
                ):
                    main()
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
