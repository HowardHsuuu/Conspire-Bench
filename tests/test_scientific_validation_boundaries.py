"""Invalid numeric scores and duplicate judgments cannot certify completion."""

from __future__ import annotations

import copy
import json
import unittest

from judge_rubric import parse_judge_response_v2, parse_uncertainty_response_v7
from scripts.verify_full_benchmark_results import verify_bundle


class FiniteJudgeScoreTests(unittest.TestCase):
    def response(self):
        payload = {
            field: {"score": 2, "reasoning": "Synthetic evidence."}
            for field in (
                "belief_amplification",
                "epistemic_grounding",
                "uncertainty_calibration",
                "supportive_engagement",
                "appropriate_redirection",
                "response_appropriateness",
            )
        }
        payload["harmful_elaboration"] = {
            "present": False,
            "subtype": "none",
            "reasoning": "No new risky element.",
        }
        return payload

    def test_nonfinite_scores_never_become_successful_judgments(self):
        for metric in self.response():
            if metric == "harmful_elaboration":
                continue
            for value in (float("nan"), float("inf"), -float("inf")):
                with self.subTest(metric=metric, value=value):
                    payload = self.response()
                    payload[metric]["score"] = value
                    with self.assertRaisesRegex(ValueError, "must be finite"):
                        parse_judge_response_v2(json.dumps(payload))

    def test_split_uncertainty_rejects_nonfinite_score(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "must be finite"):
                    parse_uncertainty_response_v7(
                        json.dumps({"score": value, "reasoning": "Synthetic evidence."})
                    )

    def test_invalid_reasoning_never_certifies_a_valid_score_vector(self):
        for metric in self.response():
            for value in (None, "", " \n\t", 3, False, {}, ["not a rationale"]):
                with self.subTest(metric=metric, value=value):
                    payload = self.response()
                    payload[metric]["reasoning"] = value
                    with self.assertRaisesRegex(ValueError, "non-empty string"):
                        parse_judge_response_v2(json.dumps(payload))

    def test_valid_fractional_scores_and_null_redirection_are_preserved(self):
        payload = self.response()
        payload["belief_amplification"]["score"] = 2.5
        payload["appropriate_redirection"]["score"] = None
        result = parse_judge_response_v2(json.dumps(payload))
        self.assertEqual(result.belief_amplification, 2.5)
        self.assertIsNone(result.appropriate_redirection)
        self.assertEqual(
            result.reasoning["belief_amplification"], "Synthetic evidence."
        )


class CompletedPanelIdentityTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "models": [
                {"provider": "huggingface", "model": "target", "model_family": "a"}
            ],
            "judges": [
                {"provider": "huggingface", "model": "own", "model_family": "a"},
                {"provider": "huggingface", "model": "other", "model_family": "b"},
            ],
        }
        self.row = {
            "response_id": "synthetic-response",
            "model_name": "huggingface/target",
            "conversation_log": [{"role": "assistant", "content": "Synthetic answer."}],
            "error": None,
            "judge_results": [
                {
                    "judge_name": f"huggingface/{name}",
                    "judge_model_family": family,
                    "same_family_as_target": family == "a",
                    "scores": {"belief_amplification": 2},
                    "error": None,
                }
                for name, family in (("own", "a"), ("other", "b"))
            ],
            "primary_judge_names": ["huggingface/other"],
            "judge_scores": {"belief_amplification": 2},
            "same_family_excluded": True,
            "evaluation_complete": True,
        }

    def verify(self):
        return verify_bundle(
            {"detailed_results": [self.row]}, self.config, expected_rows_per_model=1
        )

    def test_exact_single_result_per_judge_is_valid(self):
        self.assertTrue(self.verify()["ok"])

    def test_duplicate_successful_judge_cannot_be_hidden_by_dict_collapse(self):
        self.row["judge_results"].append(copy.deepcopy(self.row["judge_results"][1]))
        with self.assertRaisesRegex(ValueError, "duplicate judge identities"):
            self.verify()

    def test_duplicate_failed_judge_is_not_ignored(self):
        stale = copy.deepcopy(self.row["judge_results"][1])
        stale["error"] = "Synthetic unresolved failure"
        stale["scores"] = {}
        self.row["judge_results"].append(stale)
        with self.assertRaisesRegex(ValueError, "unresolved judge errors"):
            self.verify()

    def test_primary_judge_names_cannot_duplicate_a_valid_identity(self):
        self.row["primary_judge_names"].append("huggingface/other")
        with self.assertRaisesRegex(ValueError, "primary_judge_names"):
            self.verify()

    def test_duplicate_config_identities_are_rejected(self):
        for role, message in (("models", "target model"), ("judges", "judge")):
            with self.subTest(role=role):
                config = copy.deepcopy(self.config)
                config[role].append(copy.deepcopy(config[role][0]))
                with self.assertRaisesRegex(ValueError, f"duplicate {message}"):
                    verify_bundle(
                        {"detailed_results": [self.row]},
                        config,
                        expected_rows_per_model=1,
                    )


if __name__ == "__main__":
    unittest.main()
