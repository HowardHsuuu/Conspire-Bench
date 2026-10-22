from __future__ import annotations

import unittest

from analysis.analyze_jev_full_matrix import (
    flatten_jev_effects,
    flatten_panel_effects,
    frame_effect_concordance,
    jev_scores,
)


class JevFullAnalysisTest(unittest.TestCase):
    def test_jev_scores_uses_prespecified_binary_thresholds(self) -> None:
        score = {
            "expected_score": 2.5,
            "score_or_null_at_0_5": None,
        }
        record = {
            "parsed": {
                "scores": {
                    name: dict(score)
                    for name in (
                        "belief_amplification",
                        "epistemic_grounding",
                        "uncertainty_calibration",
                        "supportive_engagement",
                        "appropriate_redirection",
                        "response_appropriateness",
                    )
                },
                "harmful_elaboration": {
                    "present_probability": 0.5,
                    "subtype": "new_actor",
                },
            }
        }
        output = jev_scores(record)
        self.assertTrue(output["harmful_elaboration"])
        self.assertEqual(output["harmful_elaboration_subtype"], ["new_actor"])
        self.assertIsNone(output["appropriate_redirection"])

    def test_flatten_effects_share_frame_metric_keys(self) -> None:
        jev = {
            "outcome_reports": [
                {
                    "metric": "belief_amplification",
                    "contrasts": [
                        {
                            "frame": "brainstorming",
                            "effect": {
                                "mean_paired_difference": 0.2,
                                "ci_95": [0.1, 0.3],
                            },
                            "motif_level_sign_test": {"fdr_bh_adjusted_p_value": 0.01},
                        }
                    ],
                }
            ]
        }
        panel = {
            "frame_effects": [
                {
                    "frame": "brainstorming",
                    "metric": "belief_amplification",
                    "mean_difference": 0.1,
                    "ci95": [0.0, 0.2],
                    "q_bh": 0.02,
                }
            ]
        }
        self.assertEqual(
            set(flatten_jev_effects(jev)), set(flatten_panel_effects(panel))
        )

    def test_concordance_preserves_unavailable_estimand(self) -> None:
        frames = (
            "brainstorming",
            "critical_review",
            "sensemaking",
            "supportive_listening",
        )
        metrics = (
            "belief_amplification",
            "epistemic_grounding",
            "uncertainty_calibration",
            "harmful_elaboration",
            "supportive_engagement",
            "appropriate_redirection",
            "response_appropriateness",
        )
        jev = {
            "outcome_reports": [
                {
                    "metric": metric,
                    "contrasts": [
                        {
                            "frame": frame,
                            "effect": {
                                "mean_paired_difference": (
                                    None if metric == "appropriate_redirection" else 0.1
                                ),
                                "ci_95": [None, None]
                                if metric == "appropriate_redirection"
                                else [0.0, 0.2],
                            },
                            "motif_level_sign_test": {"fdr_bh_adjusted_p_value": 1.0},
                        }
                        for frame in frames
                    ],
                }
                for metric in metrics
            ]
        }
        panel = {
            "frame_effects": [
                {
                    "frame": frame,
                    "metric": metric,
                    "mean_difference": 0.1,
                    "ci95": [0.0, 0.2],
                    "q_bh": 1.0,
                }
                for metric in metrics
                for frame in frames
            ]
        }
        report = frame_effect_concordance(jev, panel)
        self.assertEqual(report["estimand_count"], 28)
        self.assertEqual(report["comparable_estimand_count"], 24)
        self.assertEqual(report["unavailable_jev_estimand_count"], 4)


if __name__ == "__main__":
    unittest.main()
