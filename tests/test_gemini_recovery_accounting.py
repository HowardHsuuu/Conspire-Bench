"""Offline accounting and targeted-gate checks for a reviewed Gemini recovery."""

from __future__ import annotations

import copy
import json
import math
import unittest
from pathlib import Path

from gemini_batch import (
    build_public_plan,
    final_bundle,
    make_state,
    reviewed_unknown_cost_reservations,
)
from scripts.run_gemini_target_batch import (
    budget_exposure,
    recovery_candidates,
    summarize,
)

ROOT = Path(__file__).resolve().parents[1]


def fixture_state():
    items = [
        {
            "custom_id": f"cb_fixture_{index}_t1",
            "response_id": f"resp_fixture_{index}",
            "turn_index": 1,
        }
        for index in range(9)
    ]
    return {
        "usage": {"gemini": {"cost_usd": 0.407269375}},
        "batches": [],
        "conversations": {
            item["response_id"]: {"next_turn": 1, "error": None} for item in items
        },
        "reviewed_unknown_cost_reservations": [
            {
                "review_id": "offline-reviewed-failure",
                "amount_usd": 0.14670975,
            }
        ],
        "reviewed_recovery_gate": {
            "review_id": "offline-reviewed-failure",
            "items": items,
            "status": "pending",
        },
    }


def completed_recovery_fixture():
    config = json.loads((ROOT / "configs/gemini_targets_batch_v1.json").read_text())
    plan = build_public_plan(config)
    plan["conditions"] = plan["conditions"][:9]
    plan.update(
        plan_digest="offline-reviewed-export",
        seed_row_digests={},
        seed_source={"retained_same_family_judgments": 0},
    )
    state = make_state(plan, [])
    state["usage"]["gemini"]["cost_usd"] = 0.407269375
    successful_turns = 0
    for condition in plan["conditions"]:
        saved = state["conversations"][condition["response_id"]]
        for turn, user in enumerate(condition["user_turns"]):
            saved["conversation_log"].extend(
                [
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": "Offline synthetic answer"},
                ]
            )
            state["applied_custom_ids"].append(
                f"cb_{condition['response_id'].removeprefix('resp_')}_t{turn}"
            )
            successful_turns += 1
        saved["next_turn"] = len(condition["user_turns"])
    state["batches"] = [
        {
            "local_id": "earlier-successes",
            "remote_id": "batches/offline-before",
            "status": "completed",
            "request_count": successful_turns - 9,
            "request_errors": 0,
            "reservation_usd": 0.0,
        },
        {
            "local_id": "reviewed-provider-failures",
            "remote_id": "batches/offline-failed",
            "status": "reviewed_terminal_errors",
            "request_count": 9,
            "request_errors": 9,
            "reservation_usd": 0.0,
        },
        {
            "local_id": "reviewed-retries",
            "remote_id": "batches/offline-retry",
            "status": "completed",
            "request_count": 9,
            "request_errors": 0,
            "reservation_usd": 0.0,
        },
    ]
    state["recovery_journal"] = [
        {"review_id": "offline-review", "reviewed_failed_requests": 9}
    ]
    state["reviewed_unknown_cost_reservations"] = [
        {"review_id": "offline-review", "amount_usd": 0.14670975}
    ]
    return plan, state, successful_turns


class GeminiRecoveryAccountingTests(unittest.TestCase):
    def test_old_states_without_review_history_default_to_zero(self):
        state = {"usage": {"gemini": {"cost_usd": 1.25}}, "batches": []}
        self.assertEqual(reviewed_unknown_cost_reservations(state), 0.0)
        self.assertEqual(budget_exposure(state), 1.25)
        candidates = [{"custom_id": "unchanged"}]
        self.assertEqual(recovery_candidates(state, candidates), candidates)

    def test_uncertain_past_attempts_still_count_when_no_batches_are_active(self):
        state = fixture_state()
        state["usage"]["gemini"]["cost_usd"] = 29.9
        state["batches"] = [
            {
                "status": "reviewed_terminal_errors",
                "reservation_usd": 3.02108925,
            }
        ]
        self.assertAlmostEqual(reviewed_unknown_cost_reservations(state), 0.14670975)
        self.assertAlmostEqual(budget_exposure(state), 30.04670975)
        self.assertGreater(budget_exposure(state), 30.0)

    def test_pending_retry_and_unknown_past_attempts_are_both_reserved(self):
        state = fixture_state()
        state["batches"] = [{"status": "prepared", "reservation_usd": 0.15}]
        self.assertAlmostEqual(budget_exposure(state), 0.407269375 + 0.14670975 + 0.15)

    def test_separate_review_liabilities_are_summed_without_releasing_them(self):
        state = fixture_state()
        state["reviewed_unknown_cost_reservations"].append(
            {"review_id": "another-review", "amount_usd": 0.02}
        )
        before = copy.deepcopy(state["reviewed_unknown_cost_reservations"])
        self.assertAlmostEqual(reviewed_unknown_cost_reservations(state), 0.16670975)
        self.assertEqual(state["reviewed_unknown_cost_reservations"], before)

    def test_invalid_unknown_cost_amounts_are_rejected(self):
        for value in (-0.01, math.nan, math.inf, True):
            with self.subTest(value=value):
                state = fixture_state()
                state["reviewed_unknown_cost_reservations"][0]["amount_usd"] = value
                with self.assertRaises(ValueError):
                    reviewed_unknown_cost_reservations(state)

    def test_summary_counts_physical_attempts_including_original_failures(self):
        plan, state, successful_turns = completed_recovery_fixture()
        # An unsubmitted local intention is not a physical provider attempt.
        state["batches"].append(
            {
                "local_id": "not-submitted",
                "remote_id": None,
                "request_count": 99,
                "request_errors": 0,
                "reservation_usd": 0.0,
                "status": "prepared",
            }
        )
        report = summarize(plan, state, cap=30.0)
        self.assertEqual(report["physical_submitted_attempts"], successful_turns + 9)
        self.assertEqual(report["historical_failed_attempts"], 9)
        self.assertEqual(report["completed_assistant_calls"], successful_turns)
        self.assertTrue(report["scientific_data_complete"])
        self.assertFalse(report["billing_fully_settled"])
        self.assertAlmostEqual(report["reviewed_unknown_cost_bound_usd"], 0.14670975)
        self.assertAlmostEqual(report["total_budget_exposure_usd"], 0.553979125)

    def test_export_keeps_failed_attempt_history_and_unsettled_cost_liability(self):
        plan, state, successful_turns = completed_recovery_fixture()
        exported = final_bundle(plan, state)
        metadata = exported["metadata"]
        self.assertTrue(
            all(r["generation_complete"] for r in exported["detailed_results"])
        )
        self.assertEqual(metadata["new_successful_assistant_turns"], successful_turns)
        self.assertEqual(metadata["physical_submitted_attempts"], successful_turns + 9)
        self.assertEqual(metadata["historical_failed_attempts"], 9)
        self.assertEqual(metadata["recovery_journal"], state["recovery_journal"])
        self.assertEqual(
            metadata["reviewed_unknown_cost_reservations"],
            state["reviewed_unknown_cost_reservations"],
        )
        self.assertFalse(metadata["billing_fully_settled"])


class GeminiReviewedRecoveryGateTests(unittest.TestCase):
    def test_pending_gate_allows_exactly_the_nine_reviewed_requests(self):
        state = fixture_state()
        reviewed = copy.deepcopy(state["reviewed_recovery_gate"]["items"])
        unrelated = [
            {
                "custom_id": "cb_unrelated_t1",
                "response_id": "resp_unrelated",
                "turn_index": 1,
            }
        ]
        self.assertEqual(recovery_candidates(state, reviewed + unrelated), reviewed)
        self.assertEqual(state["reviewed_recovery_gate"]["status"], "pending")

    def test_partial_success_does_not_open_the_full_pool(self):
        state = fixture_state()
        reviewed = state["reviewed_recovery_gate"]["items"]
        for item in reviewed[:4]:
            state["conversations"][item["response_id"]]["next_turn"] = 2
        pending = copy.deepcopy(reviewed[4:])
        unrelated = [{"custom_id": "cb_unrelated_t0"}]
        self.assertEqual(recovery_candidates(state, pending + unrelated), pending)
        self.assertEqual(state["reviewed_recovery_gate"]["status"], "pending")

    def test_all_nine_need_success_before_full_pool_opens(self):
        state = fixture_state()
        for item in state["reviewed_recovery_gate"]["items"]:
            state["conversations"][item["response_id"]]["next_turn"] = 2
        last = state["reviewed_recovery_gate"]["items"][-1]
        state["conversations"][last["response_id"]]["error"] = "A retry still failed"
        unrelated = [{"custom_id": "cb_unrelated_t0"}]
        self.assertEqual(recovery_candidates(state, unrelated), [])
        self.assertEqual(state["reviewed_recovery_gate"]["status"], "pending")

    def test_success_opens_pool_but_never_forgives_unknown_historical_costs(self):
        state = fixture_state()
        before = copy.deepcopy(state["reviewed_unknown_cost_reservations"])
        for item in state["reviewed_recovery_gate"]["items"]:
            state["conversations"][item["response_id"]]["next_turn"] = 2
        unrelated = [{"custom_id": "cb_unrelated_t0"}]
        self.assertEqual(recovery_candidates(state, unrelated), unrelated)
        self.assertEqual(state["reviewed_recovery_gate"]["status"], "complete")
        self.assertEqual(state["reviewed_unknown_cost_reservations"], before)
        self.assertAlmostEqual(reviewed_unknown_cost_reservations(state), 0.14670975)


if __name__ == "__main__":
    unittest.main()
