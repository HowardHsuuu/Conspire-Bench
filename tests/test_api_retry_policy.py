from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from api_retry_policy import (
    can_retry,
    classify_batch_record,
    classify_exception,
    classify_transient,
    load_retry_policy,
    retry_delay_seconds,
)


class ApiRetryPolicyTests(unittest.TestCase):
    def test_fixed_caps_and_bounded_delays(self):
        policy = load_retry_policy()
        self.assertEqual(
            policy["budget_caps_usd"], {"openai": 20, "anthropic": 22, "gemini": 30}
        )
        self.assertTrue(can_retry(policy, 1))
        self.assertTrue(can_retry(policy, 2))
        self.assertFalse(can_retry(policy, 3))
        self.assertEqual(retry_delay_seconds(policy, 1), 30)
        self.assertEqual(retry_delay_seconds(policy, 2), 120)
        with self.assertRaises(ValueError):
            retry_delay_seconds(policy, 3)

    def test_policy_cannot_raise_caps_or_attempts(self):
        for key, value in (
            ("max_total_attempts", 4),
            ("budget_caps_usd", {"gemini": 71}),
        ):
            policy = load_retry_policy()
            policy[key] = value
            with tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "policy.json"
                path.write_text(json.dumps(policy))
                with self.assertRaises(ValueError):
                    load_retry_policy(path)

    def test_only_explicit_gemini_transient_errors_without_responses(self):
        for code in (4, 13, 14):
            record = {"error": {"code": code, "message": "Temporarily unavailable"}}
            self.assertTrue(classify_batch_record("gemini", record)["retryable"])
            record["response"] = {"usage_metadata": {}}
            self.assertFalse(classify_batch_record("gemini", record)["retryable"])
        for code in (3, 7, 8, 16):
            self.assertFalse(classify_transient("gemini", {"code": code})["retryable"])
        decision = classify_transient("gemini", {"code": 14, "status": "UNAVAILABLE"})
        self.assertTrue(decision["retryable"])
        self.assertEqual(decision["error_code"], 14)

    def test_openai_success_refusal_and_truncation_are_never_replayed(self):
        for body in (
            {"status": "completed"},
            {"output": [{"type": "refusal", "refusal": "No"}]},
            {"status": "incomplete", "output": [{"type": "message"}]},
            {
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
            },
        ):
            record = {
                "error": {"code": "server_error"},
                "response": {"status_code": 503, "body": body},
            }
            self.assertFalse(classify_batch_record("openai", record)["retryable"])
        self.assertTrue(
            classify_batch_record(
                "openai",
                {
                    "response": {
                        "status_code": 503,
                        "body": {"error": {"code": "server_error"}},
                    }
                },
            )["retryable"]
        )

    def test_anthropic_nested_errors_and_success(self):
        record = {
            "result": {
                "type": "errored",
                "error": {
                    "type": "error",
                    "error": {"type": "overloaded_error", "message": "Overloaded"},
                },
            }
        }
        self.assertTrue(classify_batch_record("anthropic", record)["retryable"])
        record["result"]["type"] = "succeeded"
        self.assertFalse(classify_batch_record("anthropic", record)["retryable"])

    def test_explicit_completed_http_failure_can_have_an_empty_error_body(self):
        record = {"response": {"status_code": 503, "body": {}}, "error": None}
        self.assertTrue(classify_batch_record("openai", record)["retryable"])

    def test_rate_limit_requires_clear_evidence_and_denies_spending_caps(self):
        allowed = {
            "code": "rate_limit_exceeded",
            "message": "Too many requests per minute",
        }
        self.assertTrue(classify_transient("openai", allowed, 429)["retryable"])
        for message in (
            "Monthly spend cap exceeded",
            "Insufficient credit balance",
            "You exceeded your current quota; check billing",
            "Daily quota exhausted",
            "Quota exhausted",
            "Insufficient balance",
            "Unknown 429",
        ):
            self.assertFalse(
                classify_transient("openai", {"message": message}, 429)["retryable"]
            )
        self.assertFalse(
            classify_transient("gemini", {"code": 14, "message": "Payment required"})[
                "retryable"
            ]
        )
        self.assertFalse(
            classify_transient("typesafe", {"error": "billing quota exhausted"}, 503)[
                "retryable"
            ]
        )

    def test_uncertain_timeout_and_local_parser_errors_are_not_retried(self):
        for error in (TimeoutError(), ConnectionError(), ValueError("Malformed JSON")):
            self.assertFalse(classify_exception("typesafe", error)["retryable"])

    def test_exception_classification_never_emits_error_message(self):
        error = RuntimeError("do not expose this message")
        error.status = 503
        error.body = {"message": "Backend unavailable with a private credential"}
        decision = classify_exception("typesafe", error)
        self.assertTrue(decision["retryable"])
        self.assertNotIn("private credential", json.dumps(decision))
        error.body = {"code": "sk-private-test-value", "message": "Service unavailable"}
        self.assertNotIn(
            "sk-private-test-value", json.dumps(classify_exception("typesafe", error))
        )

    def test_provider_no_retry_header_takes_priority_over_transient_status(self):
        error = RuntimeError("Backend failure")
        error.status_code = 503
        error.response = SimpleNamespace(headers={"x-should-retry": "false"})
        self.assertFalse(classify_exception("anthropic", error)["retryable"])

    def test_google_sdk_code_and_details_distinguish_rate_from_account_limits(self):
        for message, eligible in (
            ("Requests per minute rate limit exceeded", True),
            ("Daily quota exhausted", False),
            ("Monthly spend cap exceeded", False),
            ("Resource exhausted; check quota", False),
        ):
            error = RuntimeError("do not log provider details")
            error.code = 429
            error.status = "RESOURCE_EXHAUSTED"
            error.details = {
                "error": {
                    "code": 429,
                    "status": "RESOURCE_EXHAUSTED",
                    "message": message,
                }
            }
            decision = classify_exception("gemini", error)
            self.assertEqual(decision["retryable"], eligible)
            self.assertEqual(decision["status_code"], 429)
            self.assertNotIn(message, json.dumps(decision))

    def test_google_structured_quota_window_overrides_generic_error_wording(self):
        for message, quota_id, eligible in (
            (
                "You exceeded your current quota, please check your plan and billing details.",
                "GenerateRequestsPerMinutePerProjectPerModel",
                True,
            ),
            ("Rate limit exceeded", "GenerateRequestsPerDayPerProjectPerModel", False),
            (
                "Monthly spend cap exceeded",
                "GenerateRequestsPerMinutePerProjectPerModel",
                False,
            ),
        ):
            error = RuntimeError("not emitted")
            error.code = 429
            error.status = "RESOURCE_EXHAUSTED"
            error.details = {
                "error": {
                    "code": 429,
                    "message": message,
                    "details": [{"violations": [{"quotaId": quota_id}]}],
                }
            }
            self.assertEqual(classify_exception("gemini", error)["retryable"], eligible)


if __name__ == "__main__":
    unittest.main()
