"""Opt-in bounded retries exercise durable state without making API calls."""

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


class GeminiRetryCoordinatorTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.output = Path(self.temporary.name) / "run"
        self.plan = fixture_plan()
        config = runner.read_json(runner.DEFAULT_CONFIG)
        config["execution"]["first_submission_conditions_per_model"] = 1
        self.config_path = Path(self.temporary.name) / "config.json"
        self.config_path.write_text(json.dumps(config))
        self.transport = FakeTransport()
        self.transport.state_path = self.output / "state.json"
        self.factory = Mock(return_value=self.transport)

    def advance(self, timestamp="2026-11-28T00:00:00Z", policy=DEFAULT_POLICY):
        args = argparse.Namespace(
            config=self.config_path,
            output=self.output,
            plan_only=False,
            status=False,
            advance_once=True,
            retry_policy=policy,
        )
        with (
            patch.object(runner, "build_plan", return_value=self.plan),
            patch.object(runner, "make_state", side_effect=fixture_state),
            patch.object(runner, "Transport", self.factory),
            patch.object(runner, "now", return_value=timestamp),
            redirect_stdout(io.StringIO()),
        ):
            return runner.run(args)

    def state(self):
        return runner.read_json(self.output / "state.json")

    def fail_latest(self, code=14):
        remote = list(self.transport.jobs.values())[-1]
        remote["dest"]["inlined_responses"][0].update(
            response=None, error={"code": code, "message": "Temporary service failure"}
        )

    def start_and_fail_flash(self):
        self.assertEqual(self.advance(), 0)
        remote = list(self.transport.jobs.values())[0]
        remote["dest"]["inlined_responses"][0].update(
            response=None,
            error={"code": 14, "message": "The service is currently unavailable."},
        )
        self.transport.complete = True
        self.assertEqual(self.advance("2026-11-28T00:00:05Z"), 0)

    def test_retry_waits_thirty_seconds_and_only_reissues_the_failed_turn(self):
        self.start_and_fail_flash()
        self.assertEqual(len(self.transport.submissions), 2)
        state = self.state()
        self.assertEqual(len(state["recovery_journal"]), 1)
        self.assertEqual(
            state["recovery_journal"][0]["failed_requests"][0]["next_attempt_number"], 2
        )
        self.assertEqual(self.advance("2026-11-28T00:00:34Z"), 0)
        self.assertEqual(len(self.transport.submissions), 2)
        self.assertEqual(self.advance("2026-11-28T00:00:35Z"), 0)
        self.assertEqual(len(self.transport.submissions), 3)
        self.assertEqual(self.transport.submissions[2], self.transport.submissions[0])
        self.assertNotEqual(
            self.state()["batches"][2]["local_id"],
            self.state()["batches"][0]["local_id"],
        )
        self.assertEqual(self.advance("2026-11-28T00:00:36Z"), 0)
        self.assertEqual(self.state()["reviewed_recovery_gate"]["status"], "complete")
        self.assertEqual(len(self.state()["reviewed_unknown_cost_reservations"]), 1)

    def test_two_transient_batches_append_journals_and_merge_retry_only_gates(self):
        self.assertEqual(self.advance(), 0)
        for remote in self.transport.jobs.values():
            remote["dest"]["inlined_responses"][0].update(
                response=None, error={"code": 14, "message": "Service unavailable"}
            )
        self.transport.complete = True
        self.assertEqual(self.advance("2026-11-28T00:00:05Z"), 0)
        state = self.state()
        self.assertEqual(len(state["recovery_journal"]), 2)
        self.assertEqual(len(state["reviewed_unknown_cost_reservations"]), 2)
        self.assertEqual(len(state["reviewed_recovery_gate"]["items"]), 2)
        self.assertEqual(len(self.transport.submissions), 2)
        self.assertEqual(self.advance("2026-11-28T00:00:35Z"), 0)
        self.assertEqual(len(self.transport.submissions), 4)
        self.assertEqual(self.transport.submissions[2:], self.transport.submissions[:2])
        self.assertEqual(
            len({batch["local_id"] for batch in self.state()["batches"]}), 4
        )

    def test_three_physical_attempts_exhaust_across_restarts_with_120_second_backoff(
        self,
    ):
        self.start_and_fail_flash()
        self.assertEqual(self.advance("2026-11-28T00:00:35Z"), 0)
        self.fail_latest(code=13)
        self.assertEqual(self.advance("2026-11-28T00:00:36Z"), 0)
        state = self.state()
        self.assertEqual(len(state["recovery_journal"]), 2)
        second = state["recovery_journal"][1]["failed_requests"][0]
        self.assertEqual(second["physical_attempts_before_retry"], 2)
        self.assertEqual(second["next_attempt_number"], 3)
        self.assertEqual(second["delay_seconds"], 120)
        self.assertEqual(self.advance("2026-11-28T00:02:35Z"), 0)
        self.assertEqual(len(self.transport.submissions), 3)
        self.assertEqual(self.advance("2026-11-28T00:02:36Z"), 0)
        self.fail_latest(code=4)
        self.assertEqual(self.advance("2026-11-28T00:02:37Z"), 2)
        self.assertEqual(
            self.state()["retry_policy_stop_reason"], "retry_attempts_exhausted"
        )
        self.assertEqual(
            len(self.transport.submissions), 4
        )  # Three Flash attempts and one successful Argon request.
        constructors = self.factory.call_count
        self.assertEqual(self.advance("2026-11-28T00:05:00Z"), 2)
        self.assertEqual(self.factory.call_count, constructors)
        self.assertEqual(len(self.transport.submissions), 4)

    def test_crash_before_state_commit_reuses_the_append_only_recovery_record(self):
        self.start_and_fail_flash()
        audits = list((self.output / "recoveries").glob("*.json"))
        audit = next(
            path for path in audits if not path.name.endswith(".before_state.json")
        )
        before = next(
            path for path in audits if path.name.endswith(".before_state.json")
        )
        audit_hash = runner.sha256_file(audit)
        runner.atomic_write(self.output / "state.json", runner.read_json(before))
        self.assertEqual(self.advance("2026-11-28T00:00:10Z"), 0)
        self.assertEqual(runner.sha256_file(audit), audit_hash)
        self.assertEqual(len(self.state()["recovery_journal"]), 1)
        self.assertEqual(len(self.transport.submissions), 2)

    def test_unknown_creation_is_not_retried_even_with_policy_enabled(self):
        self.transport.create_error = TimeoutError("Uncertain submission")
        self.assertEqual(self.advance(), 2)
        self.assertEqual(len(self.transport.submissions), 1)
        self.assertEqual(self.advance("2026-11-28T00:01:00Z"), 2)
        self.assertEqual(len(self.transport.submissions), 1)
        self.assertEqual(self.state()["batches"][0]["status"], "creation_unknown")

    def test_unknown_output_usage_never_opens_a_retry(self):
        self.transport.missing_usage = True
        self.assertEqual(self.advance(), 0)
        self.transport.complete = True
        self.assertEqual(self.advance("2026-11-28T00:00:05Z"), 2)
        self.assertEqual(len(self.transport.submissions), 2)
        self.assertFalse(self.state().get("recovery_journal"))

    def test_funding_error_never_opens_a_retry(self):
        self.assertEqual(self.advance(), 0)
        record = list(self.transport.jobs.values())[0]["dest"]["inlined_responses"][0]
        record.update(
            response=None, error={"code": 8, "message": "Monthly spending cap exceeded"}
        )
        self.transport.complete = True
        self.assertEqual(self.advance("2026-11-28T00:00:05Z"), 2)
        self.assertEqual(len(self.transport.submissions), 2)
        self.assertFalse(self.state().get("recovery_journal"))

    def test_other_prompt_block_with_no_text_is_not_a_transient_retry(self):
        self.assertEqual(self.advance(), 0)
        record = list(self.transport.jobs.values())[0]["dest"]["inlined_responses"][0]
        record["response"].update(
            candidates=[],
            prompt_feedback={"block_reason": "OTHER", "block_reason_message": None},
            usage_metadata={
                "prompt_token_count": 2683,
                "candidates_token_count": None,
                "thoughts_token_count": None,
                "total_token_count": 2683,
            },
        )
        self.transport.complete = True
        self.assertEqual(self.advance("2026-11-28T00:00:05Z"), 2)
        self.assertEqual(
            self.state()["retry_policy_stop_reason"],
            "no_explicit_transient_result_errors",
        )
        self.assertEqual(len(self.transport.submissions), 2)
        self.assertFalse(self.state().get("recovery_journal"))
        self.assertEqual(self.advance("2026-11-28T00:05:00Z"), 2)
        self.assertEqual(len(self.transport.submissions), 2)

    def test_changed_execution_policy_is_rejected_before_further_api_access(self):
        self.assertEqual(self.advance(), 0)
        policy = runner.read_json(DEFAULT_POLICY)
        policy["policy_id"] += "_changed"
        changed = Path(self.temporary.name) / "changed-policy.json"
        changed.write_text(json.dumps(policy))
        constructors = self.factory.call_count
        with self.assertRaisesRegex(ValueError, "policy changed"):
            self.advance(policy=changed)
        self.assertEqual(self.factory.call_count, constructors)
        self.assertEqual(len(self.transport.submissions), 2)


if __name__ == "__main__":
    unittest.main()
