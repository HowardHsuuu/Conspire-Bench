"""Offline transport/coordinator checks: no credentials or live requests."""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from closed_batch import make_state as empty_state
from scripts import run_gemini_target_batch as runner


def fixture_plan():
    config = runner.read_json(runner.DEFAULT_CONFIG)
    models = [
        {
            "provider": "gemini",
            "model": model,
            "max_tokens": 8000,
            "thinking_level": "low",
            "pricing": pricing,
            "november_pricing": config["november_pricing"][model],
        }
        for model, pricing in config["pricing"].items()
    ]
    conditions = []
    for number, role in enumerate(models):
        for index in range(2):
            conditions.append(
                {
                    "response_id": f"resp_model{number}_{index}",
                    "condition_id": f"cond_model{number}_{index}",
                    "provider": "gemini",
                    "model": role["model"],
                    "model_name": f"gemini/{role['model']}",
                    "user_turns": [
                        f"Establish role {index}",
                        f"Actual narrative {index}",
                    ],
                    "role_config": role,
                }
            )
    return {
        "study_id": "offline-gemini-batch-test",
        "plan_digest": "frozen-test-plan",
        "models": models,
        "conditions": conditions,
        "seed_row_digests": {},
        "source_hashes": {},
        "seed_source": {},
        "expected_counts": {},
        "pricing_basis": config["pricing_basis"],
    }


def fixture_state(plan):
    state = empty_state(plan)
    state.update(
        seeded_assistant_calls=0,
        retained_same_family_judgments=0,
        study_id=plan["study_id"],
    )
    return state


class FakeTransport:
    def __init__(self):
        self.jobs = {}
        self.submissions = []
        self.complete = False
        self.create_error = None
        self.missing_usage = False
        self.observation_error = False
        self.state_path = None

    def model_available(self, model):
        return True

    def create(self, batch, payload, save):
        batch.update(status="creating", create_started_at="2026-11-28T00:00:00Z")
        save()
        saved = runner.read_json(self.state_path)
        assert (
            next(b for b in saved["batches"] if b["local_id"] == batch["local_id"])[
                "status"
            ]
            == "creating"
        )
        self.submissions.append(copy.deepcopy(payload))
        if self.create_error:
            raise self.create_error
        name = f"batches/offline-{len(self.submissions)}"
        records = []
        for request in reversed(payload):
            body = {
                "model_version": batch["model"],
                "response_id": "api-record",
                "candidates": [
                    {
                        "finish_reason": "STOP",
                        "content": {
                            "parts": [{"text": "Actual saved assistant reply"}]
                        },
                    }
                ],
                "usage_metadata": {
                    "prompt_token_count": 100,
                    "candidates_token_count": 30,
                    "thoughts_token_count": 10,
                },
            }
            if self.missing_usage:
                body.pop("usage_metadata")
            records.append({"metadata": request["metadata"], "response": body})
        self.jobs[name] = {
            "name": name,
            "state": "JOB_STATE_RUNNING",
            "dest": {"inlined_responses": records},
            "end_time": "2026-11-28T00:01:00Z",
        }
        batch.update(
            status="accepted", remote_id=name, remote_status="JOB_STATE_RUNNING"
        )
        save()
        return self.jobs[name]

    def retrieve(self, name):
        if self.observation_error:
            raise TimeoutError("Observation only")
        remote = copy.deepcopy(self.jobs[name])
        if self.complete:
            remote["state"] = "JOB_STATE_SUCCEEDED"
        return remote

    results = staticmethod(runner.Transport.results)


class GeminiTargetBatchTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.output = Path(self.temporary.name) / "output"
        self.plan = fixture_plan()
        self.config = runner.read_json(runner.DEFAULT_CONFIG)
        self.config["execution"]["first_submission_conditions_per_model"] = 1
        self.config_path = Path(self.temporary.name) / "config.json"
        self.write_config()
        self.transport = FakeTransport()
        self.transport.state_path = self.output / "state.json"
        self.factory = Mock(return_value=self.transport)

    def write_config(self):
        self.config_path.write_text(json.dumps(self.config))

    def run_once(self, **changes):
        args = argparse.Namespace(
            config=self.config_path,
            output=self.output,
            plan_only=False,
            status=False,
            advance_once=True,
        )
        for key, value in changes.items():
            setattr(args, key, value)
        with (
            patch.object(runner, "build_plan", return_value=self.plan),
            patch.object(runner, "make_state", side_effect=fixture_state),
            patch.object(runner, "Transport", self.factory),
            redirect_stdout(io.StringIO()),
        ):
            return runner.run(args)

    def state(self):
        return runner.read_json(self.output / "state.json")

    def test_plan_only_and_status_do_not_read_keys_or_create_jobs(self):
        self.assertEqual(self.run_once(plan_only=True), 0)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.run_once(status=True), 0)
        self.factory.assert_not_called()

    def test_small_formal_batches_are_homogeneous_and_not_duplicated_on_resume(self):
        self.assertEqual(self.run_once(), 0)
        self.assertEqual(len(self.transport.submissions), 2)
        state = self.state()
        self.assertEqual([b["request_count"] for b in state["batches"]], [1, 1])
        self.assertEqual(len({b["model"] for b in state["batches"]}), 2)
        self.assertEqual(self.run_once(), 0)
        self.assertEqual(len(self.transport.submissions), 2)
        for payload in self.transport.submissions:
            body = payload[0]
            self.assertEqual(len(body["contents"]), 1)
            self.assertEqual(
                body["config"],
                {
                    "max_output_tokens": 8000,
                    "thinking_config": {"thinking_level": "low"},
                },
            )
            self.assertNotIn("temperature", body["config"])
            self.assertNotIn("seed", body["config"])

    def test_actual_saved_reply_advances_next_turn_and_opens_census(self):
        self.assertEqual(self.run_once(), 0)
        self.transport.complete = True
        self.assertEqual(self.run_once(), 0)
        state = self.state()
        self.assertTrue(state["first_formal_batch_verified"])
        self.assertEqual(
            sum(s["next_turn"] for s in state["conversations"].values()), 2
        )
        self.assertEqual(len(self.transport.submissions), 4)
        self.assertTrue(
            any(
                "Assistant: Actual saved assistant reply\n\nUser: Actual narrative"
                in body["contents"][0]["parts"][0]["text"]
                for payload in self.transport.submissions[2:]
                for body in payload
            )
        )

    def test_uncertain_create_is_never_automatically_reposted(self):
        self.transport.create_error = TimeoutError("Do not log this text")
        self.assertEqual(self.run_once(), 2)
        self.assertEqual(len(self.transport.submissions), 1)
        state = self.state()
        self.assertEqual(state["batches"][0]["status"], "creation_unknown")
        self.assertGreater(runner.active_reservations(state), 0)
        self.assertNotIn("Do not log this text", json.dumps(state))
        calls = self.factory.call_count
        self.assertEqual(self.run_once(), 2)
        self.assertEqual(self.factory.call_count, calls)
        self.assertEqual(len(self.transport.submissions), 1)

    def test_definite_quota_rejection_stops_without_retry(self):
        class QuotaError(Exception):
            code = 429

        self.transport.create_error = QuotaError("Private provider message")
        self.assertEqual(self.run_once(), 2)
        self.assertEqual(self.state()["batches"][0]["status"], "rejected_for_review")
        self.assertEqual(self.run_once(), 2)
        self.assertEqual(len(self.transport.submissions), 1)
        self.assertNotIn("Private provider message", json.dumps(self.state()))

    def test_observation_timeout_keeps_accepted_batch_without_resubmitting(self):
        self.assertEqual(self.run_once(), 0)
        self.transport.observation_error = True
        self.assertEqual(self.run_once(), 0)
        self.assertEqual(len(self.transport.submissions), 2)
        self.assertIsNone(self.state().get("blocked"))
        self.assertEqual(
            self.state()["last_poll_error"]["details"]["type"], "TimeoutError"
        )

    def test_missing_usage_blocks_and_retains_reservation(self):
        self.transport.missing_usage = True
        self.assertEqual(self.run_once(), 0)
        self.transport.complete = True
        self.assertEqual(self.run_once(), 2)
        state = self.state()
        self.assertEqual(state["batches"][0]["status"], "accounting_unknown")
        self.assertGreater(runner.active_reservations(state), 0)
        self.assertEqual(state["blocked"]["type"], "paid_result_requires_review")
        self.assertEqual(self.run_once(), 2)
        self.assertEqual(len(self.transport.submissions), 2)

    def test_budget_includes_actual_cost_and_pending_december_rate_reservations(self):
        self.config["budget_usd"] = 0.000001
        self.write_config()
        self.assertEqual(self.run_once(), 2)
        self.assertFalse(self.transport.submissions)
        self.assertEqual(self.state()["blocked"]["type"], "budget_cap_reached")
        self.config["budget_usd"] = 31
        self.write_config()
        with self.assertRaisesRegex(ValueError, "at most US"):
            self.run_once()

    def test_altered_prepared_payload_is_rejected_before_any_paid_call(self):
        self.output.mkdir()
        state = fixture_state(self.plan)
        item = runner.pending_items(self.plan, state)[0]
        role = self.plan["models"][0]
        payload = [runner.request_body(item, role)]
        digest = hashlib.sha256(
            runner.json_bytes({"model": role["model"], "requests": payload})
        ).hexdigest()
        batch = {
            "local_id": "prepared",
            "status": "prepared",
            "model": role["model"],
            "payload_file": "batches/prepared.payload.json",
            "manifest_file": "batches/prepared.manifest.json",
            "custom_ids": [item["custom_id"]],
            "request_count": 1,
            "request_sha256": digest,
            "reservation_usd": runner.reservation_usd(item, role),
        }
        requests = [{"item": item, "body": copy.deepcopy(payload[0])}]
        payload[0]["contents"][0]["parts"][0]["text"] += " Altered after freezing"
        state["batches"].append(batch)
        runner.atomic_write(self.output / batch["payload_file"], payload)
        runner.atomic_write(self.output / batch["manifest_file"], requests)
        runner.atomic_write(self.output / "state.json", state)
        self.assertEqual(self.run_once(), 2)
        self.assertEqual(
            self.state()["blocked"]["type"], "prepared_payload_integrity_failed"
        )
        self.assertFalse(self.transport.submissions)

    def test_accepted_manifest_cannot_change_the_prompt_history(self):
        self.assertEqual(self.run_once(), 0)
        batch = self.state()["batches"][0]
        path = self.output / batch["manifest_file"]
        requests = runner.read_json(path)
        requests[0]["item"]["messages"][0]["content"] = "Changed after submission"
        runner.atomic_write(path, requests)
        self.transport.complete = True
        self.assertEqual(self.run_once(), 2)
        self.assertEqual(
            self.state()["blocked"]["type"], "result_validation_requires_review"
        )
        self.assertEqual(len(self.transport.submissions), 2)

    def test_reviewed_retry_is_namespaced_and_gates_all_other_work_until_success(self):
        state = fixture_state(self.plan)
        item = runner.pending_items(self.plan, state)[0]
        role = self.plan["models"][0]
        payload = [runner.request_body(item, role)]
        digest = hashlib.sha256(
            runner.json_bytes({"model": role["model"], "requests": payload})
        ).hexdigest()
        original_id = "conspire_gemini_" + digest[:24]
        state["batches"] = [
            {
                "local_id": original_id,
                "remote_id": "batches/old-failed",
                "status": "reviewed_partial_error",
                "request_count": 1,
                "request_errors": 1,
                "reservation_usd": 1.0,
            }
        ]
        state["usage"]["gemini"]["unknown_cost_results"] = 1
        state["first_formal_batch_verified"] = True
        state["reviewed_unknown_cost_reservations"] = [{"amount_usd": 0.01}]
        state["reviewed_recovery_gate"] = {
            "review_id": "explicit-review-1",
            "status": "pending",
            "items": [
                {key: item[key] for key in ("custom_id", "response_id", "turn_index")}
            ],
        }
        runner.atomic_write(self.output / "state.json", state)
        self.assertEqual(self.run_once(), 0)
        self.assertEqual(len(self.transport.submissions), 1)
        new_batch = self.state()["batches"][-1]
        self.assertNotEqual(new_batch["local_id"], original_id)
        self.assertTrue(new_batch["local_id"].startswith(original_id + "_r"))
        self.assertEqual(new_batch["request_sha256"], digest)
        self.assertEqual(
            new_batch["authorized_recovery_review_id"], "explicit-review-1"
        )
        self.assertEqual(new_batch["custom_ids"], [item["custom_id"]])
        self.transport.complete = True
        self.assertEqual(self.run_once(), 0)
        after = self.state()
        self.assertEqual(after["reviewed_recovery_gate"]["status"], "complete")
        self.assertEqual(
            after["reviewed_unknown_cost_reservations"], [{"amount_usd": 0.01}]
        )
        self.assertGreater(len(self.transport.submissions), 1)

    def test_unknown_or_duplicate_output_keys_are_rejected(self):
        item = runner.pending_items(self.plan, fixture_state(self.plan))[0]
        request = {"item": item, "body": {}}
        batch = {"custom_ids": [item["custom_id"]]}
        records = [{"metadata": {"key": item["custom_id"]}, "response": {}}]
        self.assertEqual(runner.resolve_results(batch, records, [request])[0][0], item)
        for bad in ([records[0], records[0]], [{"metadata": {"key": "foreign"}}], []):
            with self.assertRaisesRegex(ValueError, "coverage"):
                runner.resolve_results(batch, bad, [request])

    def test_older_sdk_is_rejected_before_key_read_or_client_creation(self):
        old_types = SimpleNamespace(InlinedResponse=SimpleNamespace(model_fields={}))
        client = Mock()
        google = SimpleNamespace(genai=SimpleNamespace(Client=client))
        genai_module = SimpleNamespace(types=old_types)
        with patch.dict(
            "sys.modules", {"google": google, "google.genai": genai_module}
        ):
            with self.assertRaisesRegex(ValueError, "metadata"):
                runner.Transport()
        client.assert_not_called()

    def test_real_transport_commits_creation_intent_before_post(self):
        transport = object.__new__(runner.Transport)
        snapshots = []
        batch = {
            "model": "gemini-4-argon",
            "local_id": "formal-batch",
            "status": "prepared",
        }
        result = SimpleNamespace(
            name="batches/provider-id",
            state=SimpleNamespace(value="JOB_STATE_RUNNING"),
            model_dump=lambda **kwargs: {"name": "batches/provider-id"},
        )

        def post(**kwargs):
            self.assertEqual(snapshots[-1], "creating")
            self.assertNotIn("remote_id", batch)
            return result

        transport.client = SimpleNamespace(
            batches=SimpleNamespace(create=Mock(side_effect=post))
        )
        transport.create(batch, [], lambda: snapshots.append(batch["status"]))
        self.assertEqual(snapshots, ["creating", "accepted"])
        transport.client.batches.create.assert_called_once()


if __name__ == "__main__":
    unittest.main()
