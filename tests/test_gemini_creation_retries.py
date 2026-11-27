"""Definitive creation rejections are distinguished from uncertain POSTs."""

from __future__ import annotations

import argparse
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from api_retry_policy import DEFAULT_POLICY
from scripts import run_gemini_target_batch as runner
from tests.test_gemini_target_batch import FakeTransport, fixture_plan, fixture_state


class ClientError(Exception):
    def __init__(
        self,
        code=429,
        message="rate limit exceeded per minute",
        quota="RequestsPerMinute",
    ):
        self.code = code
        self.status = "RESOURCE_EXHAUSTED"
        self.details = {
            "error": {
                "code": code,
                "message": message,
                "status": self.status,
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaMetric": "generativelanguage.googleapis.com/requests",
                                "quotaId": quota,
                            }
                        ],
                    },
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": "35s",
                    },
                ],
            }
        }
        super().__init__("NEVER LOG API KEY OR FULL ERROR MESSAGE")


class GeminiCreationRetryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.output = Path(self.tmp.name) / "run"
        self.plan = fixture_plan()
        config = runner.read_json(runner.DEFAULT_CONFIG)
        config["execution"]["first_submission_conditions_per_model"] = 1
        self.config = Path(self.tmp.name) / "config.json"
        self.config.write_text(json.dumps(config))
        self.transport = FakeTransport()
        self.transport.state_path = self.output / "state.json"
        self.factory = Mock(return_value=self.transport)

    def advance(self, time="2026-11-28T00:00:00Z", resume=None):
        args = argparse.Namespace(
            config=self.config,
            output=self.output,
            plan_only=False,
            status=False,
            advance_once=True,
            retry_policy=DEFAULT_POLICY,
            resume_rejected_429=resume,
        )
        with (
            patch.object(runner, "build_plan", return_value=self.plan),
            patch.object(runner, "make_state", side_effect=fixture_state),
            patch.object(runner, "Transport", self.factory),
            patch.object(runner, "now", return_value=time),
            redirect_stdout(io.StringIO()),
        ):
            return runner.run(args)

    def state(self):
        return runner.read_json(self.output / "state.json")

    def legacy(self):
        self.transport.create_error = ClientError(
            message="generic rejection", quota="Unknown"
        )
        self.assertEqual(self.advance(), 2)
        state = self.state()
        batch = state["batches"][0]
        batch.pop("creation_attempts")
        state["blocked"]["details"] = {"type": "ClientError", "http_status": 429}
        runner.atomic_write(self.output / "state.json", state)
        lookup = {
            "read_only_batch_list": True,
            "pagination_complete": True,
            "active_jobs": 0,
            "jobs_seen": 30,
            "target": batch["local_id"],
            "matching_rejected_display_name": [],
            "state_sha256": runner.sha256_file(self.output / "state.json"),
            "request_sha256": batch["request_sha256"],
            "plan_digest": self.plan["plan_digest"],
            "observed_at": "2026-11-28T00:00:30Z",
        }
        runner.atomic_write(self.output / "rejected_creation_lookup.json", lookup)
        return batch["local_id"], state

    def test_one_reviewed_legacy_retry_keeps_ledger_and_does_not_replay_success(self):
        local_id, before = self.legacy()
        self.transport.create_error = None
        self.assertEqual(self.advance("2026-11-28T00:01:00Z", local_id), 0)
        state = self.state()
        batch = next(b for b in state["batches"] if b["local_id"] == local_id)
        self.assertEqual(len(batch["creation_attempts"]), 2)
        self.assertEqual(
            [a["status"] for a in batch["creation_attempts"]],
            ["definitively_rejected", "accepted"],
        )
        self.assertEqual(state["conversations"], before["conversations"])
        self.assertEqual(state["applied_custom_ids"], before["applied_custom_ids"])
        self.assertEqual(len(state["creation_recovery_journal"]), 1)
        self.assertEqual(self.transport.submissions[0], self.transport.submissions[1])
        with self.assertRaisesRegex(ValueError, "legacy first"):
            self.advance("2026-11-28T00:02:00Z", local_id)

    def test_legacy_retry_rejects_stale_lookup_changed_payload_and_uncertain_creation(
        self,
    ):
        for mode in ("stale", "payload", "unknown", "match"):
            with self.subTest(mode=mode):
                self.output = Path(self.tmp.name) / mode
                self.transport = FakeTransport()
                self.transport.state_path = self.output / "state.json"
                self.factory = Mock(return_value=self.transport)
                local_id, _ = self.legacy()
                if mode == "payload":
                    batch = self.state()["batches"][0]
                    path = self.output / batch["payload_file"]
                    payload = runner.read_json(path)
                    payload[0]["contents"][0]["parts"][0]["text"] += "changed"
                    runner.atomic_write(path, payload)
                elif mode == "unknown":
                    state = self.state()
                    state["batches"][0]["status"] = "creation_unknown"
                    runner.atomic_write(self.output / "state.json", state)
                elif mode == "match":
                    path = self.output / "rejected_creation_lookup.json"
                    lookup = runner.read_json(path)
                    lookup["matching_rejected_display_name"] = ["existing"]
                    runner.atomic_write(path, lookup)
                count = len(self.transport.submissions)
                with self.assertRaises(ValueError):
                    self.advance(
                        "2026-11-28T01:00:00Z"
                        if mode == "stale"
                        else "2026-11-28T00:01:00Z",
                        local_id,
                    )
                self.assertEqual(len(self.transport.submissions), count)

    def test_clear_per_minute_retries_are_bounded_and_backoff_survives_restart(self):
        self.transport.create_error = ClientError()
        self.assertEqual(self.advance(), 0)
        self.assertEqual(len(self.transport.submissions), 2)
        self.assertEqual(self.advance("2026-11-28T00:00:34Z"), 0)
        self.assertEqual(len(self.transport.submissions), 2)
        self.assertEqual(self.advance("2026-11-28T00:00:35Z"), 0)
        self.assertEqual(len(self.transport.submissions), 4)
        self.assertEqual(self.advance("2026-11-28T00:02:34Z"), 0)
        self.assertEqual(len(self.transport.submissions), 4)
        self.assertEqual(self.advance("2026-11-28T00:02:35Z"), 2)
        state = self.state()
        first = state["batches"][0]
        self.assertEqual(len(first["creation_attempts"]), 3)
        self.assertEqual(first["status"], "rejected_for_review")
        self.assertEqual(len(self.transport.submissions), 5)
        self.assertEqual(self.advance("2026-11-28T00:10:00Z"), 2)
        self.assertEqual(len(self.transport.submissions), 5)
        self.assertNotIn("NEVER LOG", json.dumps(state))
        diagnostic = first["creation_attempts"][-1]["diagnostics"]
        self.assertEqual(
            diagnostic["quota_violations"][0]["quota_id"], "RequestsPerMinute"
        )
        self.assertEqual(diagnostic["retry_after_seconds"], 35)

    def test_daily_billing_unclassified_and_5xx_or_timeout_never_auto_create_again(
        self,
    ):
        for error in (
            ClientError(message="daily quota exceeded", quota="RequestsPerDay"),
            ClientError(message="billing monthly limit", quota="RequestsPerMonth"),
            ClientError(message="Unknown exhaustion", quota="Unknown"),
            ClientError(503, "Service unavailable", "Unknown"),
            TimeoutError("Creation uncertain"),
        ):
            with self.subTest(
                error=type(error).__name__, message=getattr(error, "details", {})
            ):
                self.output = Path(self.tmp.name) / str(
                    len(list(Path(self.tmp.name).iterdir()))
                )
                self.transport = FakeTransport()
                self.transport.state_path = self.output / "state.json"
                self.factory = Mock(return_value=self.transport)
                self.transport.create_error = error
                self.assertEqual(self.advance(), 2)
                self.assertEqual(len(self.transport.submissions), 1)
                self.assertEqual(self.advance("2026-11-28T00:10:00Z"), 2)
                self.assertEqual(len(self.transport.submissions), 1)
                self.assertEqual(
                    len(self.state()["batches"][0]["creation_attempts"]), 1
                )

    def test_controlled_second_attempt_unclassified_429_does_not_get_a_third_attempt(
        self,
    ):
        local_id, _ = self.legacy()
        self.assertEqual(self.advance("2026-11-28T00:01:00Z", local_id), 2)
        self.assertEqual(len(self.transport.submissions), 2)
        self.assertEqual(len(self.state()["batches"][0]["creation_attempts"]), 2)
        self.assertEqual(self.advance("2026-11-28T00:10:00Z"), 2)
        self.assertEqual(len(self.transport.submissions), 2)


if __name__ == "__main__":
    unittest.main()
