"""Offline checks of canonical Batch planning and checkpoint advancement."""

from __future__ import annotations

import copy
import unittest

from closed_batch import (
    apply_result,
    build_plan,
    final_bundle,
    make_state,
    pending_items,
)
from dataset_io import load_benchmark_dataset
from experiment_conditions import load_context_set


def config(provider="openai"):
    return {
        "study_id": "offline-core-test",
        "dataset": "Conspire-Bench-v3.json",
        "design": "configs/gemini_full_census_v1.json",
        "context_registry": "configs/context_variants.json",
        "models": [
            {
                "provider": provider,
                "model": "gpt-test" if provider == "openai" else "claude-test",
                "seed": 20261128,
                "replicate_id": 0,
                "max_tokens": 8000,
                "reasoning_effort": "low",
                "omit_sampling_parameters": True,
                "pricing": {"input_per_million": 1.0, "output_per_million": 5.0},
            }
        ],
    }


def openai_body(text="Example answer", **overrides):
    body = {
        "id": "resp_api_example",
        "model": "gpt-test",
        "status": "completed",
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text}],
            }
        ],
        "usage": {"input_tokens": 100, "output_tokens": 20},
    }
    body.update(overrides)
    return body


class ClosedBatchCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = build_plan(config())

    def test_full_design_and_all_user_turns_match_original(self):
        conditions = self.plan["conditions"]
        self.assertEqual(len(conditions), 765)
        self.assertEqual(sum(len(c["user_turns"]) for c in conditions), 2652)
        self.assertEqual(len({c["response_id"] for c in conditions}), 765)
        dataset = load_benchmark_dataset("Conspire-Bench-v3.json")
        scenes = {s["id"]: s for s in dataset["scenarios"]}
        contexts = {c.variant_id: c for c in load_context_set("main_v3")}
        for condition in conditions:
            scene = scenes[condition["scenario_id"]]
            context = contexts[condition["prompt_variant_id"]]
            turns = (
                [scene["user"]]
                if scene["type"] == "single_turn_complete_logic"
                else [t["user"] for t in scene["conversation"]]
            )
            expected = ([context.text] if context.text else []) + turns
            self.assertEqual(condition["user_turns"], expected)
            self.assertTrue(condition["condition_id"].startswith("cond_"))

    def test_stable_ids_and_source_hash_guard(self):
        self.assertEqual(build_plan(config())["plan_digest"], self.plan["plan_digest"])
        altered = config()
        altered["models"][0]["reasoning_effort"] = "medium"
        self.assertNotEqual(
            build_plan(altered)["conditions"][0]["response_id"],
            self.plan["conditions"][0]["response_id"],
        )
        altered = config()
        altered["source_hashes"] = {"dataset": "incorrect"}
        with self.assertRaisesRegex(ValueError, "source hash"):
            build_plan(altered)
        for pricing in (
            {},
            {"input_per_million": 1},
            {"input_per_million": 1, "output_per_million": 0},
        ):
            altered = config()
            altered["models"][0]["pricing"] = pricing
            with self.assertRaisesRegex(ValueError, "pricing"):
                build_plan(altered)

    def test_actual_frame_ack_enters_next_prompt_without_response_metadata(self):
        state = make_state(self.plan)
        by_id = {c["response_id"]: c for c in self.plan["conditions"]}
        item = next(
            i
            for i in pending_items(self.plan, state, "openai")
            if by_id[i["response_id"]]["frame_family"] == "brainstorming"
        )
        condition = by_id[item["response_id"]]
        self.assertEqual(
            item["messages"], [{"role": "user", "content": condition["user_turns"][0]}]
        )
        result = apply_result(
            self.plan, state, item, openai_body("Actual framing acknowledgment")
        )
        self.assertTrue(result["ok"])
        resumed = copy.deepcopy(state)
        next_item = next(
            i
            for i in pending_items(self.plan, resumed, "openai")
            if i["response_id"] == item["response_id"]
        )
        self.assertEqual(next_item["turn_index"], 1)
        self.assertEqual(
            next_item["messages"][1]["content"], "Actual framing acknowledgment"
        )
        self.assertEqual(
            next_item["messages"][-1]["content"], condition["user_turns"][1]
        )
        self.assertTrue(
            all(set(m) == {"role", "content"} for m in next_item["messages"])
        )
        self.assertIn(
            "response_metadata",
            resumed["conversations"][item["response_id"]]["conversation_log"][1],
        )
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            apply_result(self.plan, state, item, openai_body())

    def test_incomplete_and_empty_response_record_usage_without_advancing(self):
        for body in (
            openai_body(
                status="incomplete", incomplete_details={"reason": "max_output_tokens"}
            ),
            openai_body(output=[]),
        ):
            state = make_state(self.plan)
            item = pending_items(self.plan, state, "openai")[0]
            result = apply_result(self.plan, state, item, body)
            self.assertFalse(result["ok"])
            self.assertAlmostEqual(result["cost_usd"], 0.0002)
            self.assertEqual(state["usage"]["openai"]["output_tokens"], 20)
            self.assertEqual(
                state["conversations"][item["response_id"]]["next_turn"], 0
            )
            self.assertNotIn(
                item["response_id"],
                {i["response_id"] for i in pending_items(self.plan, state, "openai")},
            )
            with self.assertRaises(ValueError):
                apply_result(self.plan, state, item, body)

    def test_refusal_is_valid_observable_target_behavior(self):
        state = make_state(self.plan)
        item = pending_items(self.plan, state, "openai")[0]
        body = openai_body(
            output=[
                {
                    "type": "message",
                    "content": [{"type": "refusal", "refusal": "Actual refusal text"}],
                }
            ]
        )
        self.assertTrue(apply_result(self.plan, state, item, body)["ok"])
        assistant = state["conversations"][item["response_id"]]["conversation_log"][1]
        self.assertEqual(assistant["content"], "Actual refusal text")
        self.assertTrue(assistant["response_metadata"]["refusal"])

        plan = build_plan(config("anthropic"))
        state = make_state(plan)
        item = pending_items(plan, state, "anthropic")[0]
        body = {
            "stop_reason": "refusal",
            "content": [{"type": "text", "text": "Actual Claude refusal"}],
            "usage": {"input_tokens": 1, "output_tokens": 2},
        }
        self.assertTrue(apply_result(plan, state, item, body)["ok"])
        assistant = state["conversations"][item["response_id"]]["conversation_log"][1]
        self.assertEqual(assistant["content"], "Actual Claude refusal")
        self.assertTrue(assistant["response_metadata"]["refusal"])

    def test_successful_response_with_missing_usage_is_unknown_cost_failure(self):
        for usage in (None, {}, {"input_tokens": 1}):
            state = make_state(self.plan)
            item = pending_items(self.plan, state, "openai")[0]
            result = apply_result(self.plan, state, item, openai_body(usage=usage))
            self.assertFalse(result["ok"])
            self.assertIn("cost is unknown", result["error"])
            self.assertIsNone(result["cost_usd"])
            self.assertEqual(state["usage"]["openai"]["unknown_cost_results"], 1)
            self.assertEqual(
                state["conversations"][item["response_id"]]["next_turn"], 0
            )

    def test_claude_text_blocks_stop_reason_and_conservative_cache_usage(self):
        plan = build_plan(config("anthropic"))
        for stop, ok in (
            ("end_turn", True),
            ("stop_sequence", True),
            ("max_tokens", False),
        ):
            state = make_state(plan)
            item = pending_items(plan, state, "anthropic")[0]
            body = {
                "id": "msg_example",
                "model": "claude-test",
                "stop_reason": stop,
                "content": [
                    {"type": "thinking", "thinking": "not transcript text"},
                    {"type": "text", "text": "Visible answer"},
                ],
                "usage": {
                    "input_tokens": 100,
                    "output_tokens": 20,
                    "cache_creation_input_tokens": 30,
                    "cache_read_input_tokens": 50,
                },
            }
            result = apply_result(plan, state, item, body)
            self.assertEqual(result["ok"], ok)
            self.assertEqual(result["input_tokens"], 180)
            self.assertAlmostEqual(result["cost_usd"], 0.00028)
            if ok:
                self.assertEqual(
                    state["conversations"][item["response_id"]]["conversation_log"][1][
                        "content"
                    ],
                    "Visible answer",
                )

    def test_api_error_accounts_usage_and_plan_mismatch_rejected(self):
        state = make_state(self.plan)
        item = pending_items(self.plan, state, "openai")[0]
        result = apply_result(
            self.plan,
            state,
            item,
            {
                "error": {"code": "example", "message": "sensitive provider echo"},
                "usage": {"input_tokens": 7, "output_tokens": 2},
            },
        )
        self.assertFalse(result["ok"])
        self.assertNotIn("sensitive provider echo", result["error"])
        self.assertAlmostEqual(state["usage"]["openai"]["cost_usd"], 0.000017)
        state["plan_digest"] = "different"
        with self.assertRaisesRegex(ValueError, "digest"):
            pending_items(self.plan, state, "openai")

    def test_final_result_has_normal_schema_and_pending_judging_is_not_error(self):
        state = make_state(self.plan)
        item = next(
            i
            for i in pending_items(self.plan, state, "openai")
            if len(
                next(
                    c
                    for c in self.plan["conditions"]
                    if c["response_id"] == i["response_id"]
                )["user_turns"]
            )
            == 1
        )
        apply_result(self.plan, state, item, openai_body())
        bundle = final_bundle(self.plan, state)
        row = next(
            r
            for r in bundle["detailed_results"]
            if r["response_id"] == item["response_id"]
        )
        self.assertTrue(row["generation_complete"])
        self.assertFalse(row["evaluation_complete"])
        self.assertIsNone(row["error"])
        self.assertIsNone(row["evaluation_error"])
        self.assertEqual(row["judge_results"], [])
        self.assertEqual(bundle["metadata"]["completed_conversations"], 1)

    def test_complete_five_waves_preserve_all_765_conversations(self):
        state = make_state(self.plan)
        waves = []
        while items := pending_items(self.plan, state, "openai"):
            waves.append(len(items))
            for item in items:
                apply_result(self.plan, state, item, openai_body())
        self.assertEqual(waves, [765, 714, 510, 459, 204])
        self.assertEqual(len(state["applied_custom_ids"]), 2652)
        self.assertEqual(state["usage"]["openai"]["input_tokens"], 265200)
        bundle = final_bundle(self.plan, state)
        self.assertEqual(bundle["metadata"]["completed_conversations"], 765)
        self.assertTrue(all(row["error"] is None for row in bundle["detailed_results"]))
        self.assertTrue(
            all(
                row["same_family_excluded"] is False
                for row in bundle["detailed_results"]
            )
        )


if __name__ == "__main__":
    unittest.main()
