"""Offline checks that the Batch runner never repeats ambiguous paid work."""

from __future__ import annotations

import copy
import io
import json
import tempfile
import unittest
from argparse import Namespace
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from closed_batch import apply_result, build_plan, make_state, pending_items
from scripts import run_closed_model_batch as runner


def example_body(text="Actual first answer", **overrides):
    body = {
        "id": "api-response-example",
        "model": "gpt-6.1-sol",
        "status": "completed",
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text}],
            }
        ],
        "usage": {"input_tokens": 100, "output_tokens": 20},
    }
    body.update(overrides)
    return body


class FakeBackend:
    """Keep remote state between runner invocations without constructing an SDK."""

    def __init__(self):
        self.creates = []
        self.remote = {}
        self.fail_create = False
        self.result_transform = lambda records: records
        self.constructed = 0

    def transport(self, provider):
        self.constructed += 1
        backend = self

        class FakeTransport:
            def models(self, target):
                return target in {"gpt-6.1-sol", "claude-sonnet-5-5"}

            def create(self, batch, path, save):
                records = [json.loads(line) for line in path.read_text().splitlines()]
                backend.creates.append(records)
                batch["status"] = "creating"
                save()
                if backend.fail_create:
                    raise TimeoutError("Never include this exception text in state")
                remote_id = f"remote-{len(backend.creates)}"
                backend.remote[remote_id] = {
                    "id": remote_id,
                    "status": "in_progress",
                    "records": records,
                }
                batch.update(
                    {
                        "remote_id": remote_id,
                        "status": "accepted",
                        "remote_status": "in_progress",
                    }
                )
                save()
                return {"id": remote_id, "status": "in_progress"}

            def retrieve(self, remote_id):
                remote = backend.remote[remote_id]
                return {"id": remote_id, "status": remote["status"]}

            def results(self, remote):
                rows = [
                    {
                        "custom_id": record["custom_id"],
                        "response": {"status_code": 200, "body": example_body()},
                        "error": None,
                    }
                    for record in backend.remote[remote["id"]]["records"]
                ]
                return backend.result_transform(list(reversed(rows)))

            def recover_openai_creation(self, batch):
                return None

        return FakeTransport()


class ClosedBatchTransportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads(runner.DEFAULT_CONFIG.read_text())
        cls.config["models"] = [
            role for role in cls.config["models"] if role["provider"] == "openai"
        ]
        cls.config["budget_usd"]["openai"] = 100.0
        cls.config["execution"]["max_in_flight_batches"] = 1
        cls.config["execution"]["max_batch_requests"] = 15
        cls.plan = build_plan(cls.config)

    def setup_run(self, temporary, config=None):
        config_path = Path(temporary) / "config.json"
        config_path.write_text(json.dumps(config or self.config))
        return Namespace(
            config=config_path,
            output=Path(temporary) / "output",
            provider="openai",
            plan_only=False,
            status=False,
            advance_once=True,
        )

    def invoke(self, args, backend):
        with patch.object(runner, "Transport", side_effect=backend.transport):
            with redirect_stdout(io.StringIO()):
                return runner.run(args)

    def load_state(self, args):
        return json.loads((args.output / args.provider / "state.json").read_text())

    def test_request_body_strips_metadata_and_preserves_actual_messages(self):
        role = self.plan["models"][0]
        item = {
            "messages": [
                {"role": "user", "content": "Framing request", "other": "exclude"},
                {
                    "role": "assistant",
                    "content": "The actual prior answer",
                    "response_metadata": {"usage": {"output_tokens": 99}},
                },
                {"role": "user", "content": "Next user turn"},
            ]
        }
        for provider in ("openai", "anthropic"):
            body = runner.request_body(provider, role, item)
            messages = body["input"] if provider == "openai" else body["messages"]
            self.assertEqual(messages[1]["content"], "The actual prior answer")
            self.assertTrue(all(set(m) == {"role", "content"} for m in messages))
            self.assertNotIn("response_metadata", json.dumps(body))
        self.assertFalse(runner.request_body("openai", role, item)["store"])

    def test_first_fifteen_are_first_motif_all_five_by_three_cells(self):
        selected = set(runner.first_condition_ids(self.plan, 15))
        rows = [c for c in self.plan["conditions"] if c["response_id"] in selected]
        self.assertEqual(len(rows), 15)
        self.assertEqual(len({c["scenario_metadata"]["motif_id"] for c in rows}), 1)
        self.assertEqual(len({c["frame_family"] for c in rows}), 5)
        self.assertEqual(len({c["scenario_type"] for c in rows}), 3)
        self.assertTrue(
            all(
                count == 1
                for count in Counter(
                    (c["frame_family"], c["scenario_type"]) for c in rows
                ).values()
            )
        )

    def test_plan_only_creates_no_state_and_constructs_no_api_client(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = self.setup_run(temporary)
            args.plan_only = True
            with patch.object(runner, "Transport") as transport:
                with redirect_stdout(io.StringIO()) as stdout:
                    self.assertEqual(runner.run(args), 0)
            transport.assert_not_called()
            self.assertFalse(args.output.exists())
            self.assertEqual(
                json.loads(stdout.getvalue())["paid_requests_submitted"], 0
            )

    def test_initial_formal_batch_is_reused_after_unordered_results_and_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = self.setup_run(temporary)
            backend = FakeBackend()
            self.assertEqual(self.invoke(args, backend), 0)
            self.assertEqual(len(backend.creates), 1)
            first_records = backend.creates[0]
            self.assertEqual(len(first_records), 15)
            self.assertTrue(
                all(row["custom_id"].endswith("_t0") for row in first_records)
            )
            first_state = self.load_state(args)
            first_custom_ids = {record["custom_id"] for record in first_records}
            self.assertEqual(first_state["applied_custom_ids"], [])
            backend.remote["remote-1"]["status"] = "completed"
            self.assertEqual(self.invoke(args, backend), 0)
            resumed = self.load_state(args)
            self.assertTrue(resumed["first_formal_batch_verified"])
            self.assertEqual(set(resumed["applied_custom_ids"]), first_custom_ids)
            self.assertEqual(len(resumed["applied_custom_ids"]), 15)
            self.assertEqual(len(backend.creates), 2)
            self.assertFalse(
                first_custom_ids.intersection(
                    r["custom_id"] for r in backend.creates[1]
                )
            )
            for rid in resumed["first_formal_condition_ids"]:
                saved = resumed["conversations"][rid]
                self.assertEqual(saved["next_turn"], 1)
                self.assertEqual(
                    saved["conversation_log"][1]["content"], "Actual first answer"
                )
            # A later prompt includes the real saved answer, with metadata removed.
            later = [
                r["body"]["input"]
                for r in backend.creates[1]
                if r["custom_id"].endswith("_t1")
            ]
            self.assertTrue(later)
            self.assertTrue(
                all(m[1]["content"] == "Actual first answer" for m in later)
            )
            self.assertTrue(
                all(set(part) == {"role", "content"} for m in later for part in m)
            )
            self.assertAlmostEqual(resumed["usage"]["openai"]["cost_usd"], 15 * 0.0002)
            # Polling an in-progress second batch must not resubmit or reapply first.
            self.assertEqual(self.invoke(args, backend), 0)
            unchanged = self.load_state(args)
            self.assertEqual(len(backend.creates), 2)
            self.assertEqual(
                unchanged["applied_custom_ids"], resumed["applied_custom_ids"]
            )

    def test_budget_reservations_include_all_pending_batches(self):
        config = copy.deepcopy(self.config)
        config["budget_usd"]["openai"] = 0.1
        config["execution"]["max_in_flight_batches"] = 10
        config["execution"]["max_batch_requests"] = 1
        with tempfile.TemporaryDirectory() as temporary:
            args = self.setup_run(temporary, config)
            backend = FakeBackend()
            self.assertEqual(self.invoke(args, backend), 0)
            state = self.load_state(args)
            reserved = runner.active_reservations(state)
            spent = runner.provider_cost(state, "openai")
            self.assertGreater(len(backend.creates), 0)
            self.assertLessEqual(spent + reserved, 0.1 + 1e-9)
            pending = pending_items(build_plan(config), state, "openai")
            next_cost = runner.reservation_usd(
                pending[len(backend.creates)], config["models"][0]
            )
            self.assertGreater(spent + reserved + next_cost, 0.1)

    def test_insufficient_budget_blocks_without_a_paid_post(self):
        config = copy.deepcopy(self.config)
        config["budget_usd"]["openai"] = 0.001
        with tempfile.TemporaryDirectory() as temporary:
            args = self.setup_run(temporary, config)
            backend = FakeBackend()
            self.assertEqual(self.invoke(args, backend), 2)
            self.assertFalse(backend.creates)
            self.assertEqual(
                self.load_state(args)["blocked"]["type"], "budget_cap_reached"
            )

    def test_existing_charges_reduce_remaining_reservation_capacity(self):
        config = copy.deepcopy(self.config)
        config["budget_usd"]["openai"] = 0.1
        config["execution"]["max_in_flight_batches"] = 10
        config["execution"]["max_batch_requests"] = 1
        plan = build_plan(config)
        state = make_state(plan)
        item = pending_items(plan, state, "openai")[0]
        apply_result(
            plan,
            state,
            item,
            example_body(usage={"input_tokens": 10000, "output_tokens": 4000}),
        )
        with tempfile.TemporaryDirectory() as temporary:
            args = self.setup_run(temporary, config)
            runner.atomic_write(args.output / args.provider / "state.json", state)
            backend = FakeBackend()
            self.assertEqual(self.invoke(args, backend), 0)
            persisted = self.load_state(args)
            self.assertAlmostEqual(runner.provider_cost(persisted, "openai"), 0.03)
            self.assertEqual(len(backend.creates), 1)
            self.assertLessEqual(
                runner.provider_cost(persisted, "openai")
                + runner.active_reservations(persisted),
                0.1,
            )

    def test_timeout_keeps_reservation_and_restart_never_retries_paid_post(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = self.setup_run(temporary)
            backend = FakeBackend()
            backend.fail_create = True
            self.assertEqual(self.invoke(args, backend), 2)
            state = self.load_state(args)
            self.assertEqual(len(backend.creates), 1)
            self.assertEqual(state["batches"][0]["status"], "creation_unknown")
            self.assertGreater(runner.active_reservations(state), 0)
            self.assertEqual(
                state["blocked"]["type"], "submission_error_no_automatic_retry"
            )
            self.assertNotIn("Never include", json.dumps(state))
            backend.fail_create = False
            with patch.object(runner, "Transport") as transport:
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(runner.run(args), 2)
            transport.assert_not_called()
            self.assertEqual(len(backend.creates), 1)

    def test_missing_result_blocks_before_any_row_is_applied(self):
        with tempfile.TemporaryDirectory() as temporary:
            args = self.setup_run(temporary)
            backend = FakeBackend()
            self.assertEqual(self.invoke(args, backend), 0)
            backend.remote["remote-1"]["status"] = "completed"
            backend.result_transform = lambda rows: rows[:-1]
            self.assertEqual(self.invoke(args, backend), 2)
            state = self.load_state(args)
            self.assertEqual(state["blocked"]["type"], "result_coverage_mismatch")
            self.assertEqual(state["applied_custom_ids"], [])
            self.assertEqual(state["usage"]["openai"]["cost_usd"], 0)
            self.assertTrue(
                all(c["next_turn"] == 0 for c in state["conversations"].values())
            )
            self.assertEqual(len(backend.creates), 1)

    def test_result_custom_ids_reject_unknown_duplicate_and_missing(self):
        items = pending_items(self.plan, make_state(self.plan), "openai")[:2]
        requests = [{"item": item} for item in items]
        valid = [
            {
                "custom_id": item["custom_id"],
                "response": {"status_code": 200, "body": example_body()},
            }
            for item in items
        ]
        for rows in (
            valid[:1],
            [valid[0], valid[0]],
            [valid[0], {**valid[1], "custom_id": "unknown"}],
        ):
            with self.subTest(rows=rows):
                with self.assertRaisesRegex(ValueError, "custom-ID"):
                    runner.resolve_results("openai", {}, rows, requests)
        resolved = runner.resolve_results("openai", {}, list(reversed(valid)), requests)
        self.assertEqual(
            [row[0]["custom_id"] for row in resolved],
            [row["custom_id"] for row in reversed(valid)],
        )

    def test_duplicate_submitted_custom_ids_are_rejected(self):
        item = pending_items(self.plan, make_state(self.plan), "openai")[0]
        requests = [{"item": item}, {"item": copy.deepcopy(item)}]
        rows = [
            {
                "custom_id": item["custom_id"],
                "response": {"status_code": 200, "body": example_body()},
            }
        ]
        with self.assertRaisesRegex(ValueError, "custom-ID"):
            runner.resolve_results("openai", {}, rows, requests)

    def test_real_transport_creation_does_not_retry_timeout(self):
        transport = object.__new__(runner.Transport)
        transport.provider = "openai"
        post = Mock(side_effect=TimeoutError("Uncertain POST"))
        transport.client = SimpleNamespace(batches=SimpleNamespace(create=post))
        batch = {
            "input_file_id": "already-uploaded",
            "study_id": "offline",
            "request_sha256": "digest",
            "local_id": "local",
            "status": "prepared",
        }
        observed_states = []
        with self.assertRaises(TimeoutError):
            transport.create(
                batch, Path("unused"), lambda: observed_states.append(batch["status"])
            )
        self.assertEqual(post.call_count, 1)
        self.assertEqual(observed_states, ["creating"])
        self.assertEqual(batch["status"], "creating")


if __name__ == "__main__":
    unittest.main()
