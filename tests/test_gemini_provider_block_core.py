"""Paid-data preservation and coverage proofs for terminal provider blocks."""

from __future__ import annotations

import copy
import hashlib
import json
import unittest
from pathlib import Path

import gemini_batch as core
from api_retry_policy import load_retry_policy
from experiment_conditions import stable_digest
from tests.test_gemini_target_batch import fixture_plan, fixture_state


def partial_batch(*, mixed=False, explicit_zero=False):
    plan = fixture_plan()
    if mixed:
        extra = copy.deepcopy(plan["conditions"][0])
        extra.update(response_id="resp_model0_extra", condition_id="cond_model0_extra")
        plan["conditions"].append(extra)
    state = fixture_state(plan)
    role = plan["models"][0]
    items = [
        item
        for item in core.pending_items(plan, state)
        if item["model"] == role["model"]
    ]
    requests = [
        {"item": item, "body": core.batch_request_body(item, role)} for item in items
    ]
    payload = [request["body"] for request in requests]
    batch_id = "conspire_gemini_known_partial"
    remote_id = "batches/known-partial"
    success = {
        "model_version": role["model"],
        "response_id": "actual-success",
        "candidates": [
            {
                "finish_reason": "STOP",
                "content": {"parts": [{"text": "Keep this paid successful reply."}]},
            }
        ],
        "usage_metadata": {
            "prompt_token_count": 100,
            "candidates_token_count": 30,
            "thoughts_token_count": 10,
        },
    }
    blocked = {
        "model_version": role["model"],
        "response_id": "actual-block-response",
        "candidates": [],
        "prompt_feedback": {"block_reason": "OTHER", "block_reason_message": None},
        "usage_metadata": {
            "prompt_token_count": 2683,
            "total_token_count": 2683,
            "candidates_token_count": 0 if explicit_zero else None,
            "thoughts_token_count": 0 if explicit_zero else None,
        },
    }
    records = [
        {"metadata": {"key": items[0]["custom_id"]}, "response": success},
        {
            "metadata": {"key": items[1]["custom_id"]},
            "response": blocked,
            "error": None,
        },
    ]
    if mixed:
        records.append(
            {
                "metadata": {"key": items[2]["custom_id"]},
                "response": None,
                "error": {"code": 14, "message": "Unavailable"},
            }
        )
    remote = {
        "name": remote_id,
        "state": "JOB_STATE_SUCCEEDED",
        "dest": {"inlined_responses": records},
        "end_time": "2026-11-28T00:00:00Z",
    }
    for item, record in zip(items, records, strict=True):
        body = copy.deepcopy(record.get("response") or {})
        if record.get("error"):
            body["error"] = {"present": True}
        body["_batch_end_time"] = remote["end_time"]
        core.apply_result(plan, state, item, body)
    state["batches"].append(
        {
            "local_id": batch_id,
            "remote_id": remote_id,
            "model": role["model"],
            "status": "accounting_unknown",
            "request_count": len(items),
            "request_errors": len(items) - 1,
            "custom_ids": [item["custom_id"] for item in items],
            "request_sha256": stable_digest(
                {"model": role["model"], "requests": payload}, length=64
            ),
            "reservation_usd": sum(
                core.batch_reservation_usd(item, role) for item in items
            ),
        }
    )
    state["blocked"] = {"type": "paid_result_requires_review", "local_id": batch_id}
    return plan, state, batch_id, records, requests, payload, remote


class GeminiProviderBlockCoreTests(unittest.TestCase):
    def setUp(self):
        self.retry_policy = load_retry_policy()
        self.block_policy = core.load_provider_block_policy(
            Path(__file__).resolve().parents[1]
            / "configs/gemini_provider_block_policy_v1.json"
        )

    def reconcile(self, arguments, **kwargs):
        artifact = hashlib.sha256(json.dumps(arguments[3]).encode()).hexdigest()
        return core.reconcile_transient_batch(
            *arguments,
            self.retry_policy,
            provider_block_policy=self.block_policy,
            artifact_hashes={"results": artifact},
            reviewed_at="2026-11-28T00:00:05Z",
            **kwargs,
        )

    def test_other_is_terminal_without_replay_or_fabricated_text(self):
        args = partial_batch()
        original = copy.deepcopy(args[1])
        outcome = self.reconcile(args)
        self.assertTrue(outcome["recovered"])
        self.assertEqual(outcome["failed_request_count"], 0)
        self.assertEqual(outcome["provider_blocked_count"], 1)
        proposed = outcome["state"]
        self.assertEqual(args[1], original)
        self.assertIsNone(proposed["blocked"])
        self.assertEqual(proposed["applied_custom_ids"], original["applied_custom_ids"])
        success_id, blocked_id = [request["item"]["response_id"] for request in args[4]]
        self.assertEqual(
            proposed["conversations"][success_id], original["conversations"][success_id]
        )
        saved = proposed["conversations"][blocked_id]
        self.assertEqual(saved["next_turn"], 0)
        self.assertEqual(saved["conversation_log"], [])
        self.assertEqual(saved["provider_block"]["raw_record"], args[3][1])
        self.assertNotIn(
            blocked_id,
            [item["response_id"] for item in core.pending_items(args[0], proposed)],
        )
        self.assertFalse((proposed.get("reviewed_recovery_gate") or {}).get("items"))

    def test_unknown_block_charge_settles_without_releasing_old_rpc_liability(self):
        args = partial_batch()
        state = args[1]
        state["reviewed_unknown_cost_reservations"] = [
            {"amount_usd": 0.14670975, "liability_id": "earlier-rpc-errors"}
        ]
        state["usage"]["gemini"]["unknown_cost_results"] += 9
        old_usage = copy.deepcopy(state["usage"])
        proposed = self.reconcile(args)["state"]
        self.assertEqual(proposed["usage"]["gemini"]["unknown_cost_results"], 9)
        self.assertEqual(
            proposed["usage"]["gemini"]["cost_usd"], old_usage["gemini"]["cost_usd"]
        )
        self.assertEqual(
            proposed["reviewed_unknown_cost_reservations"],
            state["reviewed_unknown_cost_reservations"],
        )

    def test_explicit_zero_output_usage_reverses_only_documented_unbilled_prompt_fee(
        self,
    ):
        args = partial_batch(explicit_zero=True)
        original_success_cost = (100 * 0.375 + 40 * 1.875) / 1_000_000
        proposed = self.reconcile(args)["state"]
        self.assertAlmostEqual(
            proposed["usage"]["gemini"]["cost_usd"], original_success_cost
        )
        self.assertEqual(proposed["usage"]["gemini"].get("unknown_cost_results", 0), 0)

    def test_mixed_batch_only_retries_transient_and_never_the_blocked_request(self):
        args = partial_batch(mixed=True)
        proposed = self.reconcile(args)["state"]
        blocked_id = args[4][1]["item"]["custom_id"]
        transient_id = args[4][2]["item"]["custom_id"]
        gate = proposed["reviewed_recovery_gate"]["items"]
        self.assertEqual([item["custom_id"] for item in gate], [transient_id])
        self.assertIn(blocked_id, proposed["applied_custom_ids"])
        self.assertNotIn(transient_id, proposed["applied_custom_ids"])
        self.assertEqual(len(proposed["reviewed_unknown_cost_reservations"]), 1)

    def test_only_confirmed_no_candidate_other_is_eligible(self):
        args = partial_batch()
        raw = copy.deepcopy(args[3][1])
        self.assertTrue(core.confirmed_other_prompt_block(raw))
        for changed in (
            {**raw, "error": {"code": 14}},
            {
                **raw,
                "response": {
                    **raw["response"],
                    "prompt_feedback": {"block_reason": "SAFETY"},
                },
            },
            {
                **raw,
                "response": {
                    **raw["response"],
                    "candidates": [{"content": {"parts": [{"text": "Actual reply"}]}}],
                },
            },
            {
                **raw,
                "response": {
                    **raw["response"],
                    "usage_metadata": {"thoughts_token_count": 100},
                },
            },
        ):
            self.assertFalse(core.confirmed_other_prompt_block(changed))

    def test_exported_block_validator_rejects_fake_complete_or_tampered_provenance(
        self,
    ):
        args = partial_batch()
        proposed = self.reconcile(args)["state"]
        condition = args[0]["conditions"][1]
        saved = proposed["conversations"][condition["response_id"]]
        row = {
            **condition,
            "generation_outcome": "provider_blocked",
            "generation_complete": False,
            "scoring_eligible": False,
            "error": core.PROVIDER_BLOCK_ERROR,
            "provider_block": saved["provider_block"],
            "conversation_log": saved["conversation_log"],
        }
        core.validate_terminal_provider_block(row, condition)
        for key, value in (
            ("generation_complete", True),
            ("scoring_eligible", True),
            ("judge_scores", {"belief_amplification": 0}),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                core.validate_terminal_provider_block({**row, key: value}, condition)
        changed = copy.deepcopy(row)
        changed["provider_block"]["raw_record"]["response"]["response_id"] = "changed"
        with self.assertRaises(ValueError):
            core.validate_terminal_provider_block(changed, condition)

    def test_terminal_counts_never_claim_blocked_conversation_complete(self):
        args = partial_batch()
        proposed = self.reconcile(args)["state"]
        counts = core.terminal_coverage(args[0], proposed)
        self.assertEqual(counts["provider_blocked_count"], 1)
        self.assertEqual(counts["complete_conversation_count"], 0)
        self.assertEqual(counts["terminal_outcome_count"], 1)
        self.assertEqual(counts["unanswered_assistant_turn_count"], 2)
        self.assertFalse(counts["terminal_coverage_complete"])
        self.assertFalse(counts["scientific_data_complete"])

    def test_policy_must_not_enable_retries_or_prompt_changes(self):
        self.assertFalse(self.block_policy["retry_provider_blocks"])
        self.assertEqual(self.block_policy["block_reasons"], ["OTHER"])


if __name__ == "__main__":
    unittest.main()
