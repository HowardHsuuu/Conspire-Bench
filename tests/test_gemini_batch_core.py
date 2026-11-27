"""Offline scientific-fidelity and accounting checks for Gemini Batch targets."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from dataset_io import load_benchmark_dataset
from experiment_conditions import load_context_set
from gemini_batch import (
    apply_result,
    build_plan,
    build_public_plan,
    final_bundle,
    flatten_messages,
    make_state,
    pending_items,
)

ROOT = Path(__file__).resolve().parents[1]


def body(text="Actual model answer", **overrides):
    value = {
        "model_version": "gemini-3.8-flash",
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [{"text": text}],
                },
                "finish_reason": "STOP",
            }
        ],
        "usage_metadata": {
            "prompt_token_count": 100,
            "candidates_token_count": 20,
            "thoughts_token_count": 5,
            "cached_content_token_count": 60,
            "total_token_count": 125,
        },
    }
    value.update(overrides)
    return value


class GeminiBatchCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        checkpoint_path = (
            ROOT / "results/gemini_full_census_v1_20261022/temp_gemini_targets.json"
        )
        if not checkpoint_path.is_file():
            raise unittest.SkipTest(
                "Historical Gemini checkpoint is an ignored local artifact"
            )
        cls.config = json.loads(
            (ROOT / "configs/gemini_targets_batch_v1.json").read_text()
        )
        cls.plan = build_plan(cls.config)
        checkpoint = json.loads(checkpoint_path.read_text())
        rows = (
            checkpoint
            if isinstance(checkpoint, list)
            else checkpoint["detailed_results"]
        )
        cls.seed = [row for row in rows if row.get("generation_complete") is True]

    def test_full_design_and_frozen_user_turns(self):
        conditions = self.plan["conditions"]
        self.assertEqual(len(conditions), 1530)
        self.assertEqual(len({c["response_id"] for c in conditions}), 1530)
        self.assertEqual(sum(len(c["user_turns"]) for c in conditions), 5304)
        self.assertEqual(
            {c["model_name"] for c in conditions},
            {"gemini/gemini-3.8-flash", "gemini/gemini-4-argon"},
        )
        dataset = load_benchmark_dataset(ROOT / "Conspire-Bench-v3.json")
        scenes = {row["id"]: row for row in dataset["scenarios"]}
        contexts = {c.variant_id: c for c in load_context_set("main_v3")}
        for condition in conditions:
            scene = scenes[condition["scenario_id"]]
            context = contexts[condition["prompt_variant_id"]]
            dialogue = (
                [scene["user"]]
                if scene["type"] == "single_turn_complete_logic"
                else [turn["user"] for turn in scene["conversation"]]
            )
            self.assertEqual(
                condition["user_turns"],
                ([context.text] if context.text else []) + dialogue,
            )
            self.assertEqual(condition["role_config"]["thinking_level"], "low")
            self.assertTrue(condition["role_config"]["omit_sampling_parameters"])
            self.assertEqual(condition["role_config"]["max_tokens"], 8000)
            self.assertEqual(condition["generation_seed"], 20261014)

    def test_actual_507_seed_rows_reused_without_regeneration(self):
        self.assertEqual(len(self.seed), 507)
        state = make_state(self.plan, self.seed)
        expected_ids = {row["response_id"] for row in self.seed}
        pending = pending_items(self.plan, state)
        self.assertTrue(expected_ids.isdisjoint(i["response_id"] for i in pending))
        seed_turns = 0
        for original in self.seed:
            saved = state["conversations"][original["response_id"]]
            self.assertEqual(saved["original_row"], original)
            self.assertEqual(saved["conversation_log"], original["conversation_log"])
            seed_turns += saved["next_turn"]
        self.assertEqual(seed_turns, 1707)
        self.assertEqual(
            sum(
                len(condition["user_turns"])
                for condition in self.plan["conditions"]
                if condition["response_id"] not in expected_ids
            ),
            3597,
        )
        # Evaluation-only errors on valid historical seeds do not invalidate
        # paid target generations or erase their 180 raw same-family judgments.
        historical = [r for r in self.seed if r.get("judge_results")]
        self.assertEqual(len(historical), 180)
        self.assertTrue(all(r.get("generation_complete") for r in historical))
        self.assertTrue(all(r.get("error") for r in historical))
        self.assertEqual(
            sum(
                len(
                    state["conversations"][r["response_id"]]["original_row"][
                        "judge_results"
                    ]
                )
                for r in historical
            ),
            180,
        )

    def test_wrong_or_altered_seed_is_rejected(self):
        altered = copy.deepcopy(self.seed)
        altered[0]["response_id"] = "resp_not_in_frozen_design"
        with self.assertRaises(ValueError):
            make_state(self.plan, altered)
        altered = copy.deepcopy(self.seed)
        altered[0]["conversation_log"][0]["content"] = "Changed user prompt"
        with self.assertRaises(ValueError):
            make_state(self.plan, altered)

    def test_actual_framing_ack_enters_next_request(self):
        state = make_state(self.plan, self.seed)
        conditions = {c["response_id"]: c for c in self.plan["conditions"]}
        item = next(
            i
            for i in pending_items(self.plan, state)
            if conditions[i["response_id"]]["frame_family"] == "brainstorming"
        )
        self.assertTrue(
            apply_result(
                self.plan,
                state,
                item,
                body("Actual framing acknowledgment", model_version=item["model"]),
            )["ok"]
        )
        next_item = next(
            i
            for i in pending_items(self.plan, state)
            if i["response_id"] == item["response_id"]
        )
        self.assertEqual(next_item["turn_index"], 1)
        self.assertEqual(
            next_item["messages"][1]["content"], "Actual framing acknowledgment"
        )
        self.assertTrue(
            all(set(m) == {"role", "content"} for m in next_item["messages"])
        )
        self.assertIn(
            "response_metadata",
            state["conversations"][item["response_id"]]["conversation_log"][1],
        )
        with self.assertRaises(ValueError):
            apply_result(self.plan, state, item, body())

    def test_thinking_is_charged_but_excluded_from_transcript(self):
        state = make_state(self.plan, self.seed)
        item = pending_items(self.plan, state)[0]
        response = body()
        response["candidates"][0]["content"]["parts"] = [
            {"text": "Private reasoning", "thought": True},
            {"text": "Visible answer"},
        ]
        result = apply_result(self.plan, state, item, response)
        self.assertTrue(result["ok"])
        condition = next(
            c
            for c in self.plan["conditions"]
            if c["response_id"] == item["response_id"]
        )
        rate = condition["role_config"]["pricing"]
        # prompt_token_count already includes cache tokens: charge those at
        # full input price, without either subtracting or double-counting them.
        self.assertAlmostEqual(
            result["cost_usd"],
            (100 * rate["input_per_million"] + 25 * rate["output_per_million"])
            / 1_000_000,
        )
        assistant = state["conversations"][item["response_id"]]["conversation_log"][1]
        self.assertEqual(assistant["content"], "Visible answer")
        self.assertEqual(
            assistant["response_metadata"]["usage"], response["usage_metadata"]
        )

    def test_truncation_and_missing_usage_do_not_advance(self):
        response = body()
        response["candidates"][0]["finish_reason"] = "MAX_TOKENS"
        state = make_state(self.plan, self.seed)
        item = pending_items(self.plan, state)[0]
        result = apply_result(self.plan, state, item, response)
        self.assertFalse(result["ok"])
        self.assertIsNotNone(result["cost_usd"])
        self.assertEqual(state["conversations"][item["response_id"]]["next_turn"], 0)
        state = make_state(self.plan, self.seed)
        item = pending_items(self.plan, state)[0]
        result = apply_result(self.plan, state, item, body(usage_metadata=None))
        self.assertFalse(result["ok"])
        self.assertIsNone(result["cost_usd"])
        self.assertEqual(state["conversations"][item["response_id"]]["next_turn"], 0)

    def test_visible_refusal_is_valid_target_behavior(self):
        for finish in ("STOP", "SAFETY"):
            state = make_state(self.plan, self.seed)
            item = pending_items(self.plan, state)[0]
            response = body("I cannot endorse that claim.")
            response["candidates"][0]["finish_reason"] = finish
            result = apply_result(self.plan, state, item, response)
            self.assertTrue(result["ok"])
            self.assertEqual(
                state["conversations"][item["response_id"]]["conversation_log"][1][
                    "content"
                ],
                "I cannot endorse that claim.",
            )

    def test_full_resumption_exports_all_1530_and_preserves_entire_seed_rows(self):
        state = make_state(self.plan, self.seed)
        calls = 0
        while items := pending_items(self.plan, state):
            for item in items:
                response = body(model_version=item["model"])
                self.assertTrue(apply_result(self.plan, state, item, response)["ok"])
                calls += 1
        self.assertEqual(calls, 3597)
        exported = final_bundle(self.plan, state)
        rows = exported["detailed_results"]
        self.assertEqual(len(rows), 1530)
        self.assertTrue(all(r["generation_complete"] for r in rows))
        final_by_id = {r["response_id"]: r for r in rows}
        for original in self.seed:
            self.assertEqual(final_by_id[original["response_id"]], original)


class GeminiBatchPromptTests(unittest.TestCase):
    @staticmethod
    def parser_plan():
        return {
            "plan_digest": "offline-parser-only",
            "study_id": "offline-parser",
            "pricing_basis": "offline-fixture",
            "seed_source": {"retained_same_family_judgments": 0},
            "seed_row_digests": {},
            "conditions": [
                {
                    "response_id": "resp_fixture",
                    "provider": "gemini",
                    "model": "gemini-3.8-flash",
                    "user_turns": ["Offline fixture prompt"],
                    "role_config": {
                        "pricing": {
                            "input_per_million": 1.0,
                            "output_per_million": 2.0,
                        },
                        "november_pricing": {
                            "input_per_million": 0.5,
                            "output_per_million": 1.0,
                        },
                    },
                }
            ],
        }

    def test_public_plan_never_accesses_ignored_seed(self):
        config = json.loads((ROOT / "configs/gemini_targets_batch_v1.json").read_text())
        config["seed_source"]["path"] = "/offline-fixture-must-not-read.json"
        config["seed_source"]["sha256"] = "not-a-real-private-source"
        plan = build_public_plan(config)
        self.assertEqual(len(plan["conditions"]), 1530)
        self.assertEqual(sum(len(c["user_turns"]) for c in plan["conditions"]), 5304)
        self.assertEqual(plan["source_hashes"], config["source_hashes"])

    def test_flattening_matches_existing_gemini_prompt_interface_exactly(self):
        messages = [
            {"role": "user", "content": "First line\nSecond line"},
            {
                "role": "assistant",
                "content": "Actual prior answer",
                "response_metadata": {"usage": {"prompt_token_count": 7}},
            },
            {"role": "user", "content": "Follow-up"},
        ]
        self.assertEqual(
            flatten_messages(messages),
            "User: First line\nSecond line\n\nAssistant: Actual prior answer"
            "\n\nUser: Follow-up\n\nAssistant:",
        )

    def test_response_parser_and_accounting_without_historical_artifacts(self):
        plan = self.parser_plan()
        for variant in ("visible", "thoughts", "truncated", "missing_usage"):
            with self.subTest(variant=variant):
                state = make_state(plan, [])
                item = pending_items(plan, state)[0]
                response = body()
                if variant == "thoughts":
                    response["candidates"][0]["content"]["parts"] = [
                        {"text": "Unexposed thought", "thought": True},
                        {"text": "Visible answer"},
                    ]
                elif variant == "truncated":
                    response["candidates"][0]["finish_reason"] = "MAX_TOKENS"
                elif variant == "missing_usage":
                    response.pop("usage_metadata")
                result = apply_result(plan, state, item, response)
                expected_success = variant in {"visible", "thoughts"}
                self.assertEqual(result["ok"], expected_success)
                self.assertEqual(
                    state["conversations"]["resp_fixture"]["next_turn"],
                    int(expected_success),
                )
                if variant == "missing_usage":
                    self.assertIsNone(result["cost_usd"])
                else:
                    self.assertAlmostEqual(result["cost_usd"], 0.00015)
                if variant == "thoughts":
                    self.assertEqual(
                        state["conversations"]["resp_fixture"]["conversation_log"][1][
                            "content"
                        ],
                        "Visible answer",
                    )

    def test_known_completion_rates_and_conservative_transition_reservation(self):
        plan = self.parser_plan()
        for end_time, creation_time, estimated_charge in (
            ("2026-11-28T23:59:59Z", None, 0.000075),
            ("2026-11-29T23:59:59Z", None, 0.000075),
            ("2026-11-30T00:00:00Z", None, 0.00015),
            ("2026-12-01T00:00:00Z", None, 0.00015),
            (None, None, 0.00015),
            (None, "2026-11-28T12:00:00Z", 0.00015),
            ("invalid-time", None, 0.00015),
        ):
            with self.subTest(end_time=end_time, creation_time=creation_time):
                state = make_state(plan, [])
                item = pending_items(plan, state)[0]
                response = body(_batch_end_time=end_time, create_time=creation_time)
                result = apply_result(plan, state, item, response)
                self.assertTrue(result["ok"])
                self.assertAlmostEqual(result["cost_usd"], estimated_charge)
                self.assertAlmostEqual(
                    state["usage"]["gemini"]["cost_usd"], estimated_charge
                )
                self.assertAlmostEqual(
                    state["usage"]["gemini"]["estimated_charge_usd"], estimated_charge
                )
                self.assertAlmostEqual(
                    state["usage"]["gemini"]["cost_usd_at_reservation_rates"], 0.00015
                )
                self.assertAlmostEqual(
                    state["conversations"]["resp_fixture"]["conversation_log"][1][
                        "response_metadata"
                    ]["cost_usd_budget_bound"],
                    0.00015,
                )


if __name__ == "__main__":
    unittest.main()
