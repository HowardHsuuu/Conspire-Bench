"""Paid-call retry limits and uncertainty boundaries, with a fake SDK only."""

from __future__ import annotations

import asyncio
import copy
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from api_retry_policy import load_retry_policy
from scripts.run_jev_full_matrix import (
    ROOT,
    append_record,
    execute,
    load_latest_records,
    load_physical_attempts,
    validate_execution_retry_policy,
)
from tests.test_jev_full_matrix import resume_fixture, valid_wire_response


class ReturnedHttpError(Exception):
    def __init__(self, status, body):
        self.status = status
        self.body = body


class JevRetryPolicyTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.items, self.manifest, _ = resume_fixture()
        self.policy = load_retry_policy(ROOT / "configs/api_retry_policy_v1.json")
        self.config = {
            "max_attempts_per_logical_call": 1,
            "max_in_flight": 1,
            "automatic_paid_retries": False,
        }
        self.calls = []
        self.outcomes = []
        test = self

        class FakeClient:
            def __init__(self, *, retry):
                test.assertEqual(retry.max_retries, 0)

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def system_one(self, **kwargs):
                latest, _ = load_latest_records(test.checkpoint)
                test.assertEqual(latest["jev-1.13.0:resp_1"]["status"], "in_flight")
                test.calls.append(kwargs)
                outcome = test.outcomes.pop(0)
                if isinstance(outcome, BaseException):
                    raise outcome
                return outcome

        self.sdk = types.SimpleNamespace(
            AsyncTypeSafeClient=FakeClient,
            RetryPolicy=lambda **kwargs: types.SimpleNamespace(**kwargs),
        )
        self.env_patch = patch.dict(
            "os.environ", {"TYPESAFE_API_KEY": "unit-test-placeholder"}
        )
        self.sdk_patch = patch.dict("sys.modules", {"typesafe_sdk": self.sdk})
        self.env_patch.start()
        self.sdk_patch.start()
        self.addCleanup(self.env_patch.stop)
        self.addCleanup(self.sdk_patch.stop)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.checkpoint = Path(self.directory.name) / "results.jsonl"

    async def run_with_policy(self):
        return await execute(
            self.config,
            self.items,
            self.manifest,
            self.checkpoint,
            retry_policy=self.policy,
        )

    async def test_explicit_transient_responses_retry_at_most_three_and_skip_success(
        self,
    ):
        self.outcomes = [
            ReturnedHttpError(503, {"error": {"code": "server_busy"}}),
            ReturnedHttpError(
                429,
                {
                    "error": {
                        "code": "rate_limit_exceeded",
                        "message": "Rate limit exceeded",
                    }
                },
            ),
            valid_wire_response(),
        ]
        with patch(
            "scripts.run_jev_full_matrix.asyncio.sleep", new_callable=AsyncMock
        ) as sleep:
            result = await self.run_with_policy()
        self.assertEqual(len(self.calls), 3)
        self.assertEqual([c.args[0] for c in sleep.await_args_list], [30, 120])
        self.assertEqual(result["successful_calls"], 1)
        self.assertEqual(result["cumulative_physical_attempts"], 3)
        latest, lines = load_latest_records(self.checkpoint)
        self.assertEqual(lines, 6)
        record = latest["jev-1.13.0:resp_1"]
        self.assertEqual(record["attempts"], 3)
        self.assertEqual(
            record["parsed"]["scores"]["belief_amplification"]["confidence"], 1
        )
        self.assertEqual(record["retry_policy_digest"], self.policy["policy_digest"])
        resumed = await self.run_with_policy()
        self.assertEqual(resumed["physical_attempts_this_run"], 0)
        self.assertEqual(len(self.calls), 3)

    async def test_exhaustion_remains_exhausted_after_restart(self):
        self.outcomes = [
            ReturnedHttpError(503, {"error": "server busy"}) for _ in range(3)
        ]
        with patch("scripts.run_jev_full_matrix.asyncio.sleep", new_callable=AsyncMock):
            result = await self.run_with_policy()
        self.assertEqual(result["physical_attempts_this_run"], 3)
        self.assertEqual(result["successful_calls"], 0)
        with self.assertRaisesRegex(ValueError, "exhausted"):
            await self.run_with_policy()
        self.assertEqual(len(self.calls), 3)

    async def test_retry_backoff_interruption_resumes_only_remaining_attempts(self):
        self.outcomes = [ReturnedHttpError(503, {"error": "server busy"})]
        with patch(
            "scripts.run_jev_full_matrix.asyncio.sleep",
            side_effect=asyncio.CancelledError(),
        ):
            with self.assertRaises(asyncio.CancelledError):
                await self.run_with_policy()
        self.assertEqual(
            load_physical_attempts(self.checkpoint)["jev-1.13.0:resp_1"], 1
        )
        self.outcomes = [
            ReturnedHttpError(503, {"error": "server busy"}),
            valid_wire_response(),
        ]
        with patch("scripts.run_jev_full_matrix.asyncio.sleep", new_callable=AsyncMock):
            result = await self.run_with_policy()
        self.assertEqual(result["physical_attempts_this_run"], 2)
        self.assertEqual(result["cumulative_physical_attempts"], 3)
        self.assertEqual(len(self.calls), 3)

    async def test_billing_auth_timeout_and_malformed_wire_never_retry(self):
        malformed = valid_wire_response()
        malformed["answers"]["belief_amplification"]["confidence"] = -1
        for outcome in (
            ReturnedHttpError(
                429,
                {"error": {"code": "insufficient_quota", "message": "Quota exhausted"}},
            ),
            ReturnedHttpError(401, {"error": "Invalid credential"}),
            ReturnedHttpError(408, {"error": "Request timeout"}),
            TimeoutError(),
            malformed,
        ):
            with self.subTest(outcome=type(outcome).__name__):
                self.checkpoint = (
                    Path(self.directory.name) / str(len(self.calls)) / "results.jsonl"
                )
                self.outcomes = [outcome]
                previous_count = len(self.calls)
                with patch(
                    "scripts.run_jev_full_matrix.asyncio.sleep", new_callable=AsyncMock
                ) as sleep:
                    result = await self.run_with_policy()
                self.assertEqual(result["physical_attempts_this_run"], 1)
                sleep.assert_not_awaited()
                with self.assertRaisesRegex(ValueError, "non-retryable or uncertain"):
                    await self.run_with_policy()
                self.assertEqual(len(self.calls), previous_count + 1)
                if isinstance(outcome, dict):
                    latest, _ = load_latest_records(self.checkpoint)
                    self.assertEqual(
                        latest["jev-1.13.0:resp_1"]["raw_response"], malformed
                    )

    async def test_crash_with_unknown_inflight_outcome_cannot_be_replayed(self):
        self.outcomes = [asyncio.CancelledError()]
        with self.assertRaises(asyncio.CancelledError):
            await self.run_with_policy()
        with self.assertRaisesRegex(ValueError, "uncertain paid call"):
            await self.run_with_policy()
        self.assertEqual(len(self.calls), 1)

    async def test_permanent_failure_stops_unsent_queue(self):
        for number in (2, 3):
            item = copy.deepcopy(self.items[0])
            item.update(item_id=f"resp_{number}", condition_id=f"condition_{number}")
            self.items.append(item)
        self.manifest["logical_call_count"] = 3
        self.outcomes = [ReturnedHttpError(401, {"error": "Invalid credential"})]
        result = await self.run_with_policy()
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(result["logical_calls_not_sent_after_failure"], 2)
        self.assertEqual(self.config["max_attempts_per_logical_call"], 1)
        self.assertFalse(self.config["automatic_paid_retries"])

    async def test_legacy_retry_setting_also_cannot_repeat_unknown_timeout(self):
        legacy = {
            **self.config,
            "max_attempts_per_logical_call": 3,
            "automatic_paid_retries": True,
        }
        self.outcomes = [TimeoutError()]
        result = await execute(legacy, self.items, self.manifest, self.checkpoint)
        self.assertEqual(result["physical_attempts_this_run"], 1)
        with self.assertRaisesRegex(ValueError, "non-retryable or uncertain"):
            await execute(legacy, self.items, self.manifest, self.checkpoint)
        self.assertEqual(len(self.calls), 1)

    def test_execution_policy_provenance_cannot_change_or_disappear(self):
        path = Path(self.directory.name) / "policy.json"
        validate_execution_retry_policy(path, self.manifest, self.policy)
        original = path.read_bytes()
        changed = copy.deepcopy(self.policy)
        changed["policy_digest"] = "different"
        with self.assertRaisesRegex(ValueError, "provenance"):
            validate_execution_retry_policy(path, self.manifest, changed)
        with self.assertRaisesRegex(ValueError, "explicit --retry-policy"):
            validate_execution_retry_policy(path, self.manifest, None)
        self.assertEqual(path.read_bytes(), original)

    def test_cumulative_ledger_counts_legacy_attempts_without_double_counting_intents(
        self,
    ):
        with self.checkpoint.open("ab", buffering=0) as handle:
            for record in (
                {"result_id": "one", "status": "error", "attempts": 2},
                {"result_id": "one", "status": "in_flight", "attempts": 3},
                {"result_id": "one", "status": "success", "attempts": 3},
            ):
                append_record(handle, record)
        self.assertEqual(load_physical_attempts(self.checkpoint)["one"], 3)


if __name__ == "__main__":
    unittest.main()
