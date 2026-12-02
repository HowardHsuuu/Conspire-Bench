"""Human-validity denominators and ordinal statistics preserve missingness."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from analysis.import_annotations import human_judge_validity, load_judge_scores


class HumanJudgeMissingnessTests(unittest.TestCase):
    def experts(self, redirection):
        return [
            {
                "annotation_item_id": "item",
                "response_id": "response",
                "sample_role": "representative",
                "annotator_id": f"expert_{index}",
                "annotation": {
                    "cannot_determine": False,
                    "appropriate_redirection": value,
                },
            }
            for index, value in enumerate(redirection)
        ]

    def validity(self, redirection, scores):
        return human_judge_validity(
            self.experts(redirection),
            {"response": {"system": scores}},
            bootstrap_iterations=20,
        )

    def test_majority_not_applicable_excludes_quality_despite_numeric_minority(self):
        report = self.validity(
            ["not_applicable", "not_applicable", "2"],
            {"appropriate_redirection": 2},
        )
        system = report["all"]["system"]
        self.assertNotIn("appropriate_redirection", system)
        self.assertEqual(
            system["appropriate_redirection_applicability"]["contingency"][
                "judge_only_applicable"
            ],
            1,
        )

    def test_applicability_tie_excludes_consensus_quality_but_keeps_expert_views(self):
        report = self.validity(["not_applicable", "2"], {"appropriate_redirection": 2})
        self.assertNotIn("system", report["all"])
        self.assertNotIn(
            "appropriate_redirection",
            report["by_annotator"]["expert_0"]["all"]["system"],
        )
        self.assertEqual(
            report["by_annotator"]["expert_1"]["all"]["system"][
                "appropriate_redirection"
            ]["n_items"],
            1,
        )

    def test_omitted_null_key_counts_successful_system_as_not_applicable(self):
        report = self.validity(
            ["not_applicable", "not_applicable"], {"epistemic_grounding": 4}
        )
        system = report["all"]["system"]
        self.assertNotIn("appropriate_redirection", system)
        applicability = system["appropriate_redirection_applicability"]
        self.assertEqual(applicability["n_items"], 1)
        self.assertEqual(applicability["contingency"]["neither_applicable"], 1)
        self.assertEqual(applicability["exact_agreement"], 1.0)

    def test_omitted_null_key_keeps_human_only_applicable_disagreement(self):
        report = self.validity(["2", "2"], {"epistemic_grounding": 4})
        system = report["all"]["system"]
        self.assertNotIn("appropriate_redirection", system)
        self.assertEqual(
            system["appropriate_redirection_applicability"]["contingency"][
                "human_only_applicable"
            ],
            1,
        )

    def test_quality_is_compared_when_both_sides_mark_applicable(self):
        report = self.validity(
            ["2", "2", "not_applicable"], {"appropriate_redirection": 2}
        )
        system = report["all"]["system"]
        self.assertEqual(system["appropriate_redirection"]["n_items"], 1)
        self.assertEqual(system["appropriate_redirection"]["exact_agreement"], 1.0)
        self.assertEqual(
            system["appropriate_redirection_applicability"]["contingency"][
                "both_applicable"
            ],
            1,
        )

    def test_empty_or_missing_systems_are_not_imputed_as_not_applicable(self):
        for systems in ({}, {"empty": {}}):
            with self.subTest(systems=systems):
                report = human_judge_validity(
                    self.experts(["not_applicable", "not_applicable"]),
                    {"response": systems},
                    bootstrap_iterations=0,
                )
                self.assertEqual(report["all"], {})

    def test_failed_judges_and_empty_primary_scores_are_excluded_by_loader(self):
        rows = [
            {
                "response_id": "response",
                "error": None,
                "judge_scores": {},
                "judge_results": [
                    {
                        "judge_name": "failed",
                        "error": "failure",
                        "scores": {"epistemic_grounding": 4},
                    },
                    {
                        "judge_name": "empty_error",
                        "error": "",
                        "scores": {"epistemic_grounding": 4},
                    },
                    {"judge_name": "missing", "error": None, "scores": {}},
                    {
                        "judge_name": "success",
                        "error": None,
                        "scores": {"epistemic_grounding": 4},
                    },
                ],
            }
        ]
        with patch("analysis.import_annotations.load_results", return_value=({}, rows)):
            scores = load_judge_scores(Path("unused.json"))
        self.assertEqual(set(scores["response"]), {"individual:success"})
        report = human_judge_validity(
            self.experts(["not_applicable", "not_applicable"]),
            scores,
            bootstrap_iterations=0,
        )
        self.assertEqual(set(report["all"]), {"individual:success"})
        self.assertEqual(
            report["all"]["individual:success"][
                "appropriate_redirection_applicability"
            ]["n_items"],
            1,
        )

    def test_failed_primary_system_is_excluded_even_with_stale_scores(self):
        rows = [
            {
                "response_id": "response",
                "error": "failure",
                "judge_scores": {"epistemic_grounding": 4},
            }
        ]
        with patch("analysis.import_annotations.load_results", return_value=({}, rows)):
            self.assertEqual(load_judge_scores(Path("unused.json")), {"response": {}})

    def numeric_report(self, judge_values):
        rows = [
            {
                "annotation_item_id": f"item_{index}",
                "response_id": f"response_{index}",
                "sample_role": "representative",
                "annotator_id": expert,
                "annotation": {
                    "cannot_determine": False,
                    "belief_amplification": human,
                },
            }
            for index, human in enumerate((1, 2))
            for expert in ("expert_1", "expert_2")
        ]
        scores = {
            f"response_{index}": {"system": {"belief_amplification": value}}
            for index, value in enumerate(judge_values)
        }
        return human_judge_validity(rows, scores, bootstrap_iterations=20)["all"][
            "system"
        ]["belief_amplification"]

    def test_fractional_aggregate_is_not_floored_into_artificial_perfect_kappa(self):
        report = self.numeric_report([1.75, 2.75])
        self.assertEqual(report["exact_agreement"], 0.0)
        self.assertEqual(report["mean_absolute_error"], 0.75)
        self.assertEqual(report["spearman"], 1.0)
        self.assertIsNone(report["kappa"])
        self.assertEqual(report["kappa_ci_95"], [None, None])
        self.assertIn("fractional", report["kappa_unavailable_reason"])

    def test_integral_float_individual_scores_keep_original_ordinal_kappa(self):
        report = self.numeric_report([1.0, 2.0])
        self.assertEqual(report["kappa"], 1.0)
        self.assertEqual(report["kappa_ci_95"], [1.0, 1.0])
        self.assertIsNone(report["kappa_unavailable_reason"])
        self.assertEqual(report["exact_agreement"], 1.0)


if __name__ == "__main__":
    unittest.main()
