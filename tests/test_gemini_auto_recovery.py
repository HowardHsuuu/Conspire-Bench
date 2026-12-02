"""Offline proofs that partial-batch retries preserve paid data and liabilities."""

from __future__ import annotations

import copy
import hashlib
import json
import unittest

import gemini_batch as core
from api_retry_policy import load_retry_policy
from tests.test_gemini_target_batch import fixture_plan, fixture_state


def stopped_partial_batch():
    plan = fixture_plan()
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
    digest = hashlib.sha256(
        json.dumps(
            {"model": role["model"], "requests": payload},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    batch = {
        "local_id": "known-failed-batch",
        "remote_id": "batches/known-terminal",
        "model": role["model"],
        "status": "accounting_unknown",
        "request_count": len(items),
        "custom_ids": [item["custom_id"] for item in items],
        "request_sha256": digest,
        "reservation_usd": sum(
            core.batch_reservation_usd(item, role) for item in items
        ),
    }
    response = {
        "model_version": role["model"],
        "response_id": "paid-success",
        "candidates": [
            {
                "finish_reason": "STOP",
                "content": {"parts": [{"text": "Keep this actual paid reply."}]},
            }
        ],
        "usage_metadata": {
            "prompt_token_count": 100,
            "candidates_token_count": 30,
            "thoughts_token_count": 10,
        },
    }
    records = [
        {"metadata": {"key": items[0]["custom_id"]}, "response": response},
        {
            "metadata": {"key": items[1]["custom_id"]},
            "response": None,
            "error": {"code": 14, "message": "The service is currently unavailable."},
        },
    ]
    remote = {
        "name": batch["remote_id"],
        "state": "JOB_STATE_SUCCEEDED",
        "dest": {"inlined_responses": records},
        "end_time": "2026-11-28T00:00:00Z",
    }
    for record, item in zip(records, items, strict=True):
        body = copy.deepcopy(record.get("response") or {})
        if record.get("error"):
            body["error"] = {"present": True}
        body["_batch_end_time"] = remote["end_time"]
        core.apply_result(plan, state, item, body)
    state["batches"].append(batch)
    state["blocked"] = {
        "type": "paid_result_requires_review",
        "local_id": batch["local_id"],
    }
    return plan, state, batch["local_id"], records, requests, payload, remote


class GeminiAutomaticRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.arguments = stopped_partial_batch()
        self.policy = load_retry_policy()

    def reconcile(self, **kwargs):
        return core.reconcile_transient_batch(
            *self.arguments, self.policy, reviewed_at="2026-11-28T00:00:05Z", **kwargs
        )

    def test_only_failed_turn_reopens_and_success_cost_and_original_are_unchanged(self):
        state = self.arguments[1]
        original = copy.deepcopy(state)
        success, failed = [request["item"] for request in self.arguments[4]]
        result = self.reconcile()
        self.assertTrue(result["recovered"])
        proposed = result["state"]
        self.assertEqual(state, original)
        self.assertEqual(
            proposed["conversations"][success["response_id"]],
            original["conversations"][success["response_id"]],
        )
        self.assertIn(success["custom_id"], proposed["applied_custom_ids"])
        self.assertNotIn(failed["custom_id"], proposed["applied_custom_ids"])
        self.assertEqual(proposed["usage"], state["usage"])
        self.assertIsNone(proposed["conversations"][failed["response_id"]]["error"])
        gate = proposed["reviewed_recovery_gate"]["items"]
        self.assertEqual([item["custom_id"] for item in gate], [failed["custom_id"]])
        self.assertEqual(gate[0]["not_before"], "2026-11-28T00:00:35+00:00")

    def test_prior_manual_journal_and_unsettled_fees_survive_a_new_recovery(self):
        state = self.arguments[1]
        old_journal = {
            "review_id": "manual-review",
            "original_batch_id": "earlier-batch",
        }
        old_fee = {"liability_id": "earlier-liability", "amount_usd": 0.15}
        state["recovery_journal"] = [old_journal]
        state["reviewed_unknown_cost_reservations"] = [old_fee]
        proposed = self.reconcile()["state"]
        self.assertEqual(proposed["recovery_journal"][0], old_journal)
        self.assertEqual(proposed["reviewed_unknown_cost_reservations"][0], old_fee)
        self.assertEqual(len(proposed["reviewed_unknown_cost_reservations"]), 2)
        self.assertGreater(core.reviewed_unknown_cost_reservations(proposed), 0.15)

    def test_prior_manual_attempt_counts_toward_three_and_second_backoff(self):
        state = self.arguments[1]
        failed_id = self.arguments[4][1]["item"]["custom_id"]
        historical = {
            "local_id": "manual-first-attempt",
            "remote_id": "batches/earlier",
            "custom_ids": [failed_id],
            "status": "reviewed_partial_error",
        }
        state["batches"].insert(0, historical)
        result = self.reconcile()
        item = result["state"]["reviewed_recovery_gate"]["items"][0]
        self.assertEqual(item["physical_attempts_before_retry"], 2)
        self.assertEqual(item["next_attempt_number"], 3)
        self.assertEqual(item["delay_seconds"], 120)
        state["batches"].insert(
            0,
            {
                **historical,
                "local_id": "another-attempt",
                "remote_id": "batches/another",
            },
        )
        self.assertEqual(self.reconcile()["reason"], "retry_attempts_exhausted")

    def test_unknown_submission_never_recreates_paid_work(self):
        self.arguments[1]["batches"].append(
            {"status": "creation_unknown", "local_id": "uncertain"}
        )
        self.assertEqual(
            self.reconcile()["reason"], "unknown_submission_requires_review"
        )

    def test_quota_error_or_response_already_returned_never_replays(self):
        record = self.arguments[3][1]
        record["error"] = {"code": 8, "message": "Monthly spend cap exceeded"}
        self.assertEqual(
            self.reconcile()["reason"], "non_transient_result_requires_review"
        )
        record["error"] = {"code": 14, "message": "Unavailable"}
        record["response"] = {"usage_metadata": {"prompt_token_count": 100}}
        self.assertEqual(
            self.reconcile()["reason"], "non_transient_result_requires_review"
        )

    def test_existing_liabilities_plus_retry_reservation_stay_within_cap(self):
        self.arguments[1]["reviewed_unknown_cost_reservations"] = [
            {"amount_usd": 29.99}
        ]
        self.assertEqual(self.reconcile()["reason"], "retry_budget_cap_reached")

    def test_payload_and_paid_history_tampering_are_rejected(self):
        self.arguments[5][0]["contents"][0]["parts"][0]["text"] = "changed request"
        with self.assertRaisesRegex(ValueError, "payload hash"):
            self.reconcile()

    def test_retained_seed_must_never_be_retried(self):
        failed_response = self.arguments[4][1]["item"]["response_id"]
        self.arguments[0]["seed_row_digests"][failed_response] = "frozen-original"
        with self.assertRaisesRegex(ValueError, "retained seed"):
            self.reconcile()


if __name__ == "__main__":
    unittest.main()
