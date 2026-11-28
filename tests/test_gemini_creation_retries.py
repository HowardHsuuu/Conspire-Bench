"""Definitive creation rejections are distinguished from uncertain POSTs."""

from __future__ import annotations

import argparse
import copy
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

    def advance(self, time="2026-11-28T00:00:00Z", resume=None, final=None):
        args = argparse.Namespace(
            config=self.config,
            output=self.output,
            plan_only=False,
            status=False,
            advance_once=True,
            retry_policy=DEFAULT_POLICY,
            resume_rejected_429=resume,
            resume_reviewed_429_once=final,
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

    def reviewed_twice(self):
        local_id, _ = self.legacy()
        error = ClientError(message="billing quota restriction", quota="Unknown")
        error.details["error"]["details"] = []
        self.transport.create_error = error
        self.assertEqual(self.advance("2026-11-28T00:01:00Z", local_id), 2)
        self.fresh_lookup(local_id)
        return local_id, self.state()

    def fresh_lookup(self, local_id):
        state = self.state()
        batch = next(b for b in state["batches"] if b["local_id"] == local_id)
        lookup = {
            "read_only_batch_list": True,
            "pagination_complete": True,
            "active_jobs": 0,
            "jobs_seen": 30,
            "target": local_id,
            "matching_rejected_display_name": [],
            "state_sha256": runner.sha256_file(self.output / "state.json"),
            "request_sha256": batch["request_sha256"],
            "plan_digest": self.plan["plan_digest"],
            "observed_at": "2026-11-28T00:01:30Z",
        }
        runner.atomic_write(self.output / "rejected_creation_lookup.json", lookup)

    def test_new_user_review_allows_final_third_post_preserving_two_prior_attempts(
        self,
    ):
        local_id, before = self.reviewed_twice()
        self.assertEqual(len(self.transport.submissions), 2)
        prior = before["batches"][0]["creation_resume_review_id"]
        prior_hash = runner.sha256_file(self.output / "recoveries" / (prior + ".json"))
        self.transport.create_error = None
        self.assertEqual(self.advance("2026-11-28T00:02:00Z", final=local_id), 0)
        state = self.state()
        batch = next(b for b in state["batches"] if b["local_id"] == local_id)
        self.assertEqual(
            batch["creation_attempts"][:2], before["batches"][0]["creation_attempts"]
        )
        self.assertEqual(
            [a["attempt_number"] for a in batch["creation_attempts"]], [1, 2, 3]
        )
        self.assertEqual(batch["creation_attempts"][2]["status"], "accepted")
        self.assertEqual(state["conversations"], before["conversations"])
        self.assertEqual(state["applied_custom_ids"], before["applied_custom_ids"])
        self.assertEqual(state["usage"], before["usage"])
        self.assertEqual(len(state["creation_recovery_journal"]), 2)
        self.assertEqual(
            state["creation_recovery_journal"][0],
            before["creation_recovery_journal"][0],
        )
        self.assertEqual(
            runner.sha256_file(self.output / "recoveries" / (prior + ".json")),
            prior_hash,
        )
        self.assertEqual(self.transport.submissions[0], self.transport.submissions[2])
        count = len(self.transport.submissions)
        with self.assertRaisesRegex(ValueError, "reviewed second"):
            self.advance("2026-11-28T00:03:00Z", final=local_id)
        self.assertEqual(len(self.transport.submissions), count)

    def test_final_third_rejection_or_uncertainty_never_produces_a_fourth_post(self):
        for error in (
            ClientError(),
            ClientError(message="Unknown", quota="Unknown"),
            ClientError(503),
            TimeoutError("uncertain"),
        ):
            with self.subTest(error=type(error).__name__):
                self.output = Path(self.tmp.name) / str(
                    len(list(Path(self.tmp.name).iterdir()))
                )
                self.transport = FakeTransport()
                self.transport.state_path = self.output / "state.json"
                self.factory = Mock(return_value=self.transport)
                local_id, before = self.reviewed_twice()
                self.transport.create_error = error
                self.assertEqual(
                    self.advance("2026-11-28T00:02:00Z", final=local_id), 2
                )
                self.assertEqual(len(self.transport.submissions), 3)
                state = self.state()
                self.assertEqual(
                    state["batches"][0]["creation_attempts"][:2],
                    before["batches"][0]["creation_attempts"],
                )
                self.assertEqual(len(state["batches"][0]["creation_attempts"]), 3)
                self.assertEqual(state["conversations"], before["conversations"])
                self.assertEqual(state["usage"], before["usage"])
                self.assertEqual(self.advance("2026-11-28T00:10:00Z"), 2)
                with self.assertRaises(ValueError):
                    self.advance("2026-11-28T00:10:00Z", final=local_id)
                self.assertEqual(len(self.transport.submissions), 3)

    def test_final_review_rejects_unbound_lookup_modified_results_and_missing_proof(
        self,
    ):
        modes = (
            "stale",
            "incomplete",
            "matching",
            "remote_active",
            "wrong_state",
            "payload",
            "remote_id",
            "uncertain",
            "exhausted",
            "prior_proof",
            "usage",
            "success",
            "over_cap",
        )
        for mode in modes:
            with self.subTest(mode=mode):
                self.output = Path(self.tmp.name) / mode
                self.transport = FakeTransport()
                self.transport.state_path = self.output / "state.json"
                self.factory = Mock(return_value=self.transport)
                local_id, state = self.reviewed_twice()
                batch = state["batches"][0]
                lookup_path = self.output / "rejected_creation_lookup.json"
                lookup = runner.read_json(lookup_path)
                if mode in {
                    "stale",
                    "incomplete",
                    "matching",
                    "remote_active",
                    "wrong_state",
                }:
                    key, value = {
                        "stale": ("observed_at", "2026-11-27T00:00:00Z"),
                        "incomplete": ("pagination_complete", False),
                        "matching": ("matching_rejected_display_name", ["existing"]),
                        "remote_active": ("active_jobs", 1),
                        "wrong_state": ("state_sha256", "wrong"),
                    }[mode]
                    lookup[key] = value
                    runner.atomic_write(lookup_path, lookup)
                elif mode == "payload":
                    path = self.output / batch["payload_file"]
                    payload = runner.read_json(path)
                    payload[0]["contents"][0]["parts"][0]["text"] += "changed"
                    runner.atomic_write(path, payload)
                elif mode == "prior_proof":
                    path = (
                        self.output
                        / "recoveries"
                        / (batch["creation_resume_review_id"] + ".json")
                    )
                    prior = runner.read_json(path)
                    prior["authorized_next_creation_attempt"] = 99
                    runner.atomic_write(path, prior)
                elif mode == "over_cap":
                    config = runner.read_json(self.config)
                    config["budget_usd"] = 0
                    self.config.write_text(json.dumps(config))
                else:
                    if mode == "remote_id":
                        batch["remote_id"] = "batches/existing"
                    elif mode == "uncertain":
                        batch["creation_attempts"][1]["status"] = "creation_unknown"
                    elif mode == "exhausted":
                        batch["creation_attempts"].append(
                            copy.deepcopy(batch["creation_attempts"][1])
                        )
                    elif mode == "usage":
                        state["usage"]["gemini"]["cost_usd"] += 0.01
                    elif mode == "success":
                        state["applied_custom_ids"].append("some-success")
                    runner.atomic_write(self.output / "state.json", state)
                    self.fresh_lookup(local_id)
                count = len(self.transport.submissions)
                with self.assertRaises(ValueError):
                    self.advance("2026-11-28T00:02:00Z", final=local_id)
                self.assertEqual(len(self.transport.submissions), count)
                config = runner.read_json(self.config)
                config["budget_usd"] = 30
                self.config.write_text(json.dumps(config))

    def test_final_recovery_crash_review_proof_is_idempotent_without_changing_ledger(
        self,
    ):
        local_id, before = self.reviewed_twice()
        state_sha = runner.sha256_file(self.output / "state.json")
        states = []
        for time in ("2026-11-28T00:02:00Z", "2026-11-28T00:03:00Z"):
            state = copy.deepcopy(before)
            with patch.object(runner, "now", return_value=time):
                runner.resume_reviewed_429_once(
                    self.plan, state, self.output, local_id, 30, state_sha, lambda: None
                )
            states.append(state)
        self.assertEqual(
            states[0]["creation_recovery_journal"],
            states[1]["creation_recovery_journal"],
        )
        self.assertEqual(
            states[0]["batches"][0]["creation_attempts"],
            before["batches"][0]["creation_attempts"],
        )

    def test_creation_recovery_flags_are_mutually_exclusive(self):
        local_id, _ = self.reviewed_twice()
        count = len(self.transport.submissions)
        with self.assertRaisesRegex(ValueError, "only one"):
            self.advance("2026-11-28T00:02:00Z", resume=local_id, final=local_id)
        self.assertEqual(len(self.transport.submissions), count)


if __name__ == "__main__":
    unittest.main()
