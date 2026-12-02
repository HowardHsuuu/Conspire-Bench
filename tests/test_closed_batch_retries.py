"""Offline proof that opt-in logical retries preserve data and spending bounds."""

from __future__ import annotations

import copy
import io
import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from api_retry_policy import DEFAULT_POLICY, load_retry_policy
from closed_batch import build_plan, make_state, pending_items
from scripts import run_closed_model_batch as runner
from tests.test_closed_batch_transport import FakeBackend, example_body


class ClosedLogicalRetryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads(runner.DEFAULT_CONFIG.read_text())
        cls.config["models"] = [
            role for role in cls.config["models"] if role["provider"] == "openai"
        ]
        cls.config["execution"]["max_in_flight_batches"] = 1
        cls.config["execution"]["max_batch_requests"] = 15
        cls.plan = build_plan(cls.config)
        cls.policy = load_retry_policy(DEFAULT_POLICY)

    def setup_run(self, temporary):
        path = Path(temporary) / "config.json"
        path.write_text(json.dumps(self.config))
        return Namespace(
            config=path,
            output=Path(temporary) / "output",
            provider="openai",
            plan_only=False,
            status=False,
            advance_once=True,
            retry_policy=DEFAULT_POLICY,
        )

    def invoke(self, args, backend, seconds):
        moment = datetime(2026, 11, 28, tzinfo=timezone.utc) + timedelta(
            seconds=seconds
        )
        with (
            patch.object(runner, "Transport", side_effect=backend.transport),
            patch.object(runner, "now", return_value=moment.isoformat()),
            redirect_stdout(io.StringIO()),
        ):
            return runner.run(args)

    def state(self, args):
        return json.loads((args.output / "openai/state.json").read_text())

    @staticmethod
    def fail_one(backend, custom_id):
        def transform(rows):
            for row in rows:
                if row["custom_id"] == custom_id:
                    row["response"] = {
                        "status_code": 503,
                        "body": {"error": {"type": "server_error"}},
                    }
            return rows

        backend.result_transform = transform

    def test_resume_retries_only_failed_turn_twice_with_backoff_and_new_namespace(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = self.setup_run(temporary)
            backend = FakeBackend()
            self.assertEqual(self.invoke(args, backend, 0), 0)
            first_payload = backend.creates[0]
            failed = first_payload[0]["custom_id"]
            self.fail_one(backend, failed)
            backend.remote["remote-1"]["status"] = "completed"
            self.assertEqual(self.invoke(args, backend, 1), 0)
            retained = self.state(args)
            self.assertEqual(len(retained["applied_custom_ids"]), 14)
            self.assertEqual(len(backend.creates), 1)
            self.assertEqual(self.invoke(args, backend, 30), 0)
            self.assertEqual(len(backend.creates), 1)
            self.assertEqual(self.invoke(args, backend, 31), 0)
            self.assertEqual(len(backend.creates), 2)
            self.assertEqual(backend.creates[1], [first_payload[0]])
            second = self.state(args)["batches"][-1]
            self.assertEqual(second["logical_attempt_numbers"], {failed: 2})
            backend.remote["remote-2"]["status"] = "completed"
            self.assertEqual(self.invoke(args, backend, 32), 0)
            self.assertEqual(self.invoke(args, backend, 151), 0)
            self.assertEqual(len(backend.creates), 2)
            self.assertEqual(self.invoke(args, backend, 152), 0)
            third = self.state(args)["batches"][-1]
            self.assertNotEqual(second["local_id"], third["local_id"])
            self.assertEqual(second["request_sha256"], third["request_sha256"])
            self.assertEqual(third["logical_attempt_numbers"], {failed: 3})
            backend.result_transform = lambda rows: rows
            backend.remote["remote-3"]["status"] = "completed"
            self.assertEqual(self.invoke(args, backend, 153), 0)
            recovered = self.state(args)
            self.assertTrue(recovered["first_formal_batch_verified"])
            self.assertEqual(recovered["automatic_retry_queue"], {})
            self.assertEqual(len(recovered["applied_custom_ids"]), 15)
            self.assertEqual(
                len(recovered["unreported_attempt_charge_reservations"]), 2
            )
            self.assertEqual(recovered["usage"]["openai"]["unknown_cost_results"], 2)
            for rid, before in retained["conversations"].items():
                if before["next_turn"]:
                    self.assertEqual(recovered["conversations"][rid], before)
            counts = {}
            for payload in backend.creates:
                for record in payload:
                    counts[record["custom_id"]] = counts.get(record["custom_id"], 0) + 1
            self.assertEqual(counts[failed], 3)
            self.assertTrue(all(n == 1 for key, n in counts.items() if key != failed))

    def test_third_failure_blocks_and_restart_never_creates_fourth_attempt(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = self.setup_run(temporary)
            backend = FakeBackend()
            self.invoke(args, backend, 0)
            failed = backend.creates[0][0]["custom_id"]
            self.fail_one(backend, failed)
            for remote, result_time, submit_time in (
                ("remote-1", 1, 31),
                ("remote-2", 32, 152),
            ):
                backend.remote[remote]["status"] = "completed"
                self.assertEqual(self.invoke(args, backend, result_time), 0)
                self.assertEqual(self.invoke(args, backend, submit_time), 0)
            backend.remote["remote-3"]["status"] = "completed"
            self.assertEqual(self.invoke(args, backend, 153), 2)
            self.assertEqual(self.invoke(args, backend, 1000), 2)
            state = self.state(args)
            self.assertEqual(len(backend.creates), 3)
            self.assertEqual(runner.physical_attempts(state, failed), 3)
            self.assertEqual(len(state["unreported_attempt_charge_reservations"]), 3)
            self.assertEqual(state["blocked"]["type"], "paid_result_requires_review")

    def test_old_unknown_charge_prevents_new_paid_work_even_after_batch_finishes(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = self.setup_run(temporary)
            backend = FakeBackend()
            self.invoke(args, backend, 0)
            self.fail_one(backend, backend.creates[0][0]["custom_id"])
            backend.remote["remote-1"]["status"] = "completed"
            self.invoke(args, backend, 1)
            state = self.state(args)
            state["usage"]["openai"]["cost_usd"] = 19.99
            path = args.output / "openai/state.json"
            path.write_text(json.dumps(state))
            self.assertGreater(runner.budget_exposure(state, "openai"), 20)
            self.assertEqual(self.invoke(args, backend, 31), 2)
            self.assertEqual(len(backend.creates), 1)

    def test_uncertain_creation_still_stops_without_paid_retry(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = self.setup_run(temporary)
            backend = FakeBackend()
            backend.fail_create = True
            self.assertEqual(self.invoke(args, backend, 0), 2)
            self.assertEqual(self.invoke(args, backend, 1000), 2)
            self.assertEqual(len(backend.creates), 1)
            self.assertEqual(
                self.state(args)["batches"][0]["status"], "creation_unknown"
            )

    def test_changed_retry_policy_cannot_silently_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = self.setup_run(temporary)
            backend = FakeBackend()
            self.invoke(args, backend, 0)
            args.retry_policy = None
            with self.assertRaises(ValueError):
                self.invoke(args, backend, 1000)
            self.assertEqual(len(backend.creates), 1)

    def one_record(self, provider="openai", body=None, error=True):
        config = json.loads(runner.DEFAULT_CONFIG.read_text())
        config["models"] = [r for r in config["models"] if r["provider"] == provider]
        plan = build_plan(config)
        state = make_state(plan)
        item = pending_items(plan, state, provider)[0]
        role = plan["models"][0]
        batch = {
            "local_id": "offline-batch",
            "remote_id": "offline-remote",
            "status": "accepted",
            "custom_ids": [item["custom_id"]],
            "request_count": 1,
            "reservation_usd": runner.reservation_usd(item, role),
        }
        state["batches"] = [batch]
        request = {"item": item, "body": runner.request_body(provider, role, item)}
        if provider == "openai":
            record = {
                "custom_id": item["custom_id"],
                "error": None,
                "response": {
                    "status_code": 503 if error else 200,
                    "body": body or {"error": {"type": "server_error"}},
                },
            }
        else:
            record = {
                "custom_id": item["custom_id"],
                "result": {
                    "type": "errored",
                    "error": {"type": "error", "error": {"type": "overloaded_error"}},
                },
            }
        return plan, state, item, role, batch, request, record

    def test_anthropic_typed_overload_is_retryable_and_input_is_not_mutated(self):
        plan, state, item, role, batch, request, record = self.one_record("anthropic")
        original = copy.deepcopy(state)
        proposed = runner.apply_retry_aware_batch(
            "anthropic",
            plan,
            state,
            batch["local_id"],
            [record],
            [request],
            role,
            self.policy,
        )
        self.assertEqual(state, original)
        self.assertIn(item["custom_id"], proposed["automatic_retry_queue"])
        self.assertEqual(proposed["conversations"][item["response_id"]]["next_turn"], 0)
        self.assertEqual(len(proposed["unreported_attempt_charge_reservations"]), 1)

    def test_known_failed_usage_is_charged_without_advancing_or_double_reserving(self):
        body = {
            "error": {"type": "server_error"},
            "usage": {"input_tokens": 100, "output_tokens": 5},
        }
        plan, state, item, role, batch, request, record = self.one_record(body=body)
        proposed = runner.apply_retry_aware_batch(
            "openai",
            plan,
            state,
            batch["local_id"],
            [record],
            [request],
            role,
            self.policy,
        )
        self.assertAlmostEqual(proposed["usage"]["openai"]["cost_usd"], 0.000125)
        self.assertEqual(runner.unreported_charge_reservations(proposed), 0)
        self.assertEqual(proposed["conversations"][item["response_id"]]["next_turn"], 0)

    def test_nontransient_truncation_and_success_missing_usage_never_schedule_retry(
        self,
    ):
        cases = [
            (
                True,
                {
                    "error": {
                        "code": "insufficient_quota",
                        "message": "Monthly spend cap",
                    }
                },
            ),
            (False, example_body(status="incomplete")),
            (False, example_body(usage=None)),
        ]
        for is_error, body in cases:
            with self.subTest(is_error=is_error, keys=list(body)):
                plan, state, _, role, batch, request, record = self.one_record(
                    body=body, error=is_error
                )
                proposed = runner.apply_retry_aware_batch(
                    "openai",
                    plan,
                    state,
                    batch["local_id"],
                    [record],
                    [request],
                    role,
                    self.policy,
                )
                self.assertTrue(proposed.get("blocked"))
                self.assertEqual(proposed["automatic_retry_queue"], {})


if __name__ == "__main__":
    unittest.main()
