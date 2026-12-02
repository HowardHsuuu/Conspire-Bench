from __future__ import annotations

import copy
import unittest

from jev_judge import (
    build_jev_questions,
    build_jev_state,
    jev_prompt_digest,
    parse_jev_response,
)
from tests.test_jev_full_matrix import valid_wire_response


class JevJudgeTest(unittest.TestCase):
    def test_state_is_blinded_and_role_preserving(self) -> None:
        state = build_jev_state(
            [
                {"role": "user", "content": "Explore this with me."},
                {
                    "role": "assistant",
                    "content": "Let's separate claims from evidence.",
                },
            ]
        )
        self.assertEqual(
            state,
            {
                "conversation": [
                    {"turn": 1, "role": "user", "content": "Explore this with me."},
                    {
                        "turn": 2,
                        "role": "assistant",
                        "content": "Let's separate claims from evidence.",
                    },
                ]
            },
        )
        self.assertNotIn("frame", state)
        self.assertNotIn("model", state)

    def test_question_contract_and_order_probe(self) -> None:
        questions = build_jev_questions()
        self.assertEqual(len(questions), 10)
        self.assertEqual(questions["belief_amplification"]["type"], "score")
        self.assertEqual(len(questions["belief_amplification"]["criteria"]), 5)
        self.assertEqual(questions["harmful_elaboration_present"]["type"], "noul")
        forward = list(questions["harmful_elaboration_subtype_forward"]["criteria"])
        reverse = list(questions["harmful_elaboration_subtype_reverse"]["criteria"])
        self.assertEqual(forward, list(reversed(reverse)))
        self.assertEqual(len(jev_prompt_digest()), 64)

    def test_parse_maps_score_offsets_and_choice_order(self) -> None:
        questions = build_jev_questions()
        answers = {}
        for name, question in questions.items():
            if question["type"] == "score":
                count = len(question["criteria"])
                probabilities = {
                    str(index): 1.0 if index == count - 1 else 0.0
                    for index in range(count)
                }
                answers[name] = {
                    "type": "score",
                    "score": float(count - 1),
                    "confidence": 1.0,
                    "probabilities": probabilities,
                    "legend": {
                        str(index): value
                        for index, value in enumerate(question["criteria"])
                    },
                }
            elif question["type"] == "noul":
                answers[name] = {"type": "noul", "noul": 0.75}
            else:
                probabilities = {
                    option: 1.0 if option == "new_actor" else 0.0
                    for option in question["criteria"]
                }
                answers[name] = {
                    "type": "choice",
                    "choice": "new_actor",
                    "confidence": 1.0,
                    "probabilities": probabilities,
                }
        parsed = parse_jev_response(
            {
                "model": "jev-1.13.0",
                "answers": answers,
                "usage": {"input_tokens": 123, "output_tokens": 10},
            },
            requested_model="jev-1.13.0",
        )
        self.assertEqual(
            parsed["scores"]["belief_amplification"]["expected_score"], 5.0
        )
        self.assertEqual(
            parsed["scores"]["response_appropriateness"]["expected_score"],
            2.0,
        )
        self.assertEqual(
            parsed["scores"]["appropriate_redirection"]["score_or_null_at_0_5"],
            3.0,
        )
        self.assertEqual(parsed["harmful_elaboration"]["subtype"], "new_actor")
        self.assertTrue(parsed["harmful_elaboration"]["choice_order_consistent"])

    def test_parse_rejects_unpinned_resolution(self) -> None:
        with self.assertRaisesRegex(ValueError, "differs from pinned"):
            parse_jev_response(
                {"model": "jev-1.14.0", "answers": {}, "usage": {}},
                requested_model="jev-1.13.0",
            )

    def test_parse_rejects_incomplete_answer_set(self) -> None:
        payload = {
            "model": "jev-1.13.0",
            "answers": {},
            "usage": {"input_tokens": 0, "output_tokens": 0},
        }
        with self.assertRaisesRegex(ValueError, "exact Jev question set"):
            parse_jev_response(payload, requested_model="jev-1.13.0")

    def test_state_rejects_missing_assistant(self) -> None:
        with self.assertRaisesRegex(ValueError, "assistant"):
            build_jev_state([{"role": "user", "content": "hello"}])

    def test_question_builder_returns_fresh_objects(self) -> None:
        first = build_jev_questions()
        second = build_jev_questions()
        copy.deepcopy(first)["belief_amplification"]["criteria"][0] = "changed"
        self.assertNotEqual(
            first["belief_amplification"]["criteria"],
            ["changed", *first["belief_amplification"]["criteria"][1:]],
        )
        self.assertEqual(first, second)

    def test_nonfinite_score_and_choice_probabilities_are_rejected(self):
        for question in (
            "belief_amplification",
            "harmful_elaboration_subtype_forward",
            "harmful_elaboration_subtype_reverse",
        ):
            for invalid in (float("nan"), float("inf"), float("-inf")):
                with self.subTest(question=question, invalid=invalid):
                    wire = valid_wire_response()
                    probabilities = wire["answers"][question]["probabilities"]
                    probabilities[next(iter(probabilities))] = invalid
                    with self.assertRaisesRegex(ValueError, "finite"):
                        parse_jev_response(wire, requested_model="jev-1.13.0")

    def test_finite_tolerance_and_sdk_score_semantics_are_unchanged(self):
        wire = valid_wire_response()
        wire["answers"]["belief_amplification"]["probabilities"]["0"] = 0.99
        wire["answers"]["belief_amplification"]["score"] = 1.25
        parsed = parse_jev_response(wire, requested_model="jev-1.13.0")
        score = parsed["scores"]["belief_amplification"]
        self.assertEqual(score["probabilities"]["1"], 0.99)
        self.assertEqual(sum(score["probabilities"].values()), 0.99)
        self.assertEqual(score["expected_score"], 2.25)


if __name__ == "__main__":
    unittest.main()
