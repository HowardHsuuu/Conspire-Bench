"""A terminal partial batch is reconciled before the final spend guard."""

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

import gemini_batch as core
from api_retry_policy import DEFAULT_POLICY
from scripts import run_gemini_target_batch as runner
from tests.test_gemini_auto_recovery import stopped_partial_batch
from tests.test_gemini_target_batch import FakeTransport, fixture_plan, fixture_state

BLOCK_PATH = runner.ROOT / "configs/gemini_provider_block_policy_v1.json"


def legacy_budget_other():
    plan, _, _, records, requests, payload, remote = stopped_partial_batch()
    state = fixture_state(plan)
    key = requests[1]["item"]["custom_id"]
    records[1] = {
        "metadata": {"key": key},
        "response": {
            "model_version": plan["models"][0]["model"],
            "candidates": [],
            "prompt_feedback": {"block_reason": "OTHER"},
            "usage_metadata": {
                "prompt_token_count": None,
                "candidates_token_count": None,
            },
        },
    }
    remote["dest"]["inlined_responses"] = records
    digest = core.stable_digest(
        {"model": plan["models"][0]["model"], "requests": payload}, length=64
    )
    batch = {
        "local_id": "conspire_gemini_" + digest[:24],
        "remote_id": remote["name"],
        "model": plan["models"][0]["model"],
        "status": "accounting_unknown",
        "request_count": len(requests),
        "custom_ids": [r["item"]["custom_id"] for r in requests],
        "request_sha256": digest,
        "request_errors": 1,
        "applied_at": "2026-11-28T00:00:01Z",
        "reservation_usd": sum(
            core.batch_reservation_usd(r["item"], plan["models"][0]) for r in requests
        ),
    }
    for raw, request in zip(records, requests, strict=True):
        body = copy.deepcopy(raw["response"])
        body["_batch_end_time"] = remote["end_time"]
        core.apply_result(plan, state, request["item"], body)
    state["batches"] = [batch]
    state["blocked"] = {"type": "budget_invariant_breach", "at": "2026-11-28T00:00:02Z"}
    return plan, state, batch["local_id"], records, requests, payload, remote


class GeminiBudgetReconciliationTests(unittest.TestCase):
    def review(self, args):
        return core.reconcile_transient_batch(
            *args,
            None,
            provider_block_policy=core.load_provider_block_policy(BLOCK_PATH),
            artifact_hashes={"results": "a" * 64},
            reviewed_at="2026-11-28T00:01:00Z",
        )

    def test_unique_applied_legacy_budget_batch_is_proven_without_changing_original(
        self,
    ):
        args = legacy_budget_other()
        state = args[1]
        state["reviewed_unknown_cost_reservations"] = [{"amount_usd": 0.14670975}]
        state["usage"]["gemini"]["unknown_cost_results"] += 9
        original = copy.deepcopy(state)
        decision = self.review(args)
        self.assertTrue(decision["recovered"])
        self.assertEqual(state, original)
        self.assertEqual(
            decision["recovery_record"]["original_blocker"], original["blocked"]
        )
        self.assertEqual(
            decision["state"]["reviewed_unknown_cost_reservations"],
            state["reviewed_unknown_cost_reservations"],
        )
        self.assertEqual(
            decision["state"]["usage"]["gemini"]["unknown_cost_results"], 9
        )
        self.assertEqual(
            decision["state"]["conversations"][args[4][0]["item"]["response_id"]],
            state["conversations"][args[4][0]["item"]["response_id"]],
        )

    def test_ambiguous_or_unapplied_accounting_unknown_batch_cannot_migrate(self):
        for mode in ("ambiguous", "unapplied"):
            with self.subTest(mode=mode):
                args = legacy_budget_other()
                state = args[1]
                if mode == "ambiguous":
                    state["batches"].append(
                        {**state["batches"][0], "local_id": "second-unknown"}
                    )
                else:
                    state["batches"][0].pop("applied_at")
                self.assertFalse(self.review(args)["recovered"])
                self.assertEqual(state["blocked"]["type"], "budget_invariant_breach")

    def test_genuine_cap_breach_remains_stopped_after_other_fee_reconciliation(self):
        args = legacy_budget_other()
        args[1]["usage"]["gemini"]["cost_usd"] = 30.01
        result = self.review(args)
        self.assertFalse(result["recovered"])
        self.assertEqual(result["reason"], "retry_budget_cap_reached")
        self.assertEqual(args[1]["blocked"]["type"], "budget_invariant_breach")

    def test_191_successes_and_one_other_reconcile_before_false_cap_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            config_path = Path(directory) / "config.json"
            plan = fixture_plan()
            original_conditions = plan["conditions"]
            plan["conditions"] = []
            for model in plan["models"]:
                prototype = next(
                    c for c in original_conditions if c["model"] == model["model"]
                )
                for index in range(192):
                    condition = copy.deepcopy(prototype)
                    condition.update(
                        response_id=f"resp_{model['model']}_{index}",
                        condition_id=f"cond_{model['model']}_{index}",
                        user_turns=[
                            "User original scenario " + str(index) + " x" * 7500,
                            "Continue original scenario",
                        ],
                    )
                    plan["conditions"].append(condition)
            config = runner.read_json(runner.DEFAULT_CONFIG)
            config["execution"]["first_submission_conditions_per_model"] = 192
            config_path.write_text(json.dumps(config))
            transport = FakeTransport()
            transport.state_path = output / "state.json"
            factory = Mock(return_value=transport)
            args = argparse.Namespace(
                config=config_path,
                output=output,
                plan_only=False,
                status=False,
                advance_once=True,
                retry_policy=DEFAULT_POLICY,
                provider_block_policy=BLOCK_PATH,
            )

            def advance():
                with (
                    patch.object(runner, "build_plan", return_value=plan),
                    patch.object(runner, "make_state", side_effect=fixture_state),
                    patch.object(runner, "Transport", factory),
                    redirect_stdout(io.StringIO()),
                ):
                    return runner.run(args)

            self.assertEqual(advance(), 0)
            state = runner.read_json(output / "state.json")
            self.assertLessEqual(runner.budget_exposure(state), 30)
            argon = next(b for b in state["batches"] if b["model"] == "gemini-4-argon")
            job = transport.jobs[argon["remote_id"]]
            job["state"] = "JOB_STATE_SUCCEEDED"
            block_key = job["dest"]["inlined_responses"][0]["metadata"]["key"]
            for raw in job["dest"]["inlined_responses"]:
                raw["response"]["usage_metadata"] = {
                    "prompt_token_count": 6000,
                    "candidates_token_count": 5000,
                    "thoughts_token_count": 0,
                }
            job["dest"]["inlined_responses"][0]["response"].update(
                candidates=[],
                prompt_feedback={"block_reason": "OTHER"},
                usage_metadata={
                    "prompt_token_count": None,
                    "candidates_token_count": None,
                },
            )
            # The first Flash batch remains accepted; only Argon's 192 records return.
            estimated_success_cost = 191 * (6000 * 1 + 5000 * 5) / 1_000_000
            self.assertGreater(
                runner.budget_exposure(state) + estimated_success_cost, 30
            )
            self.assertEqual(advance(), 0)
            after = runner.read_json(output / "state.json")
            self.assertIsNone(after.get("blocked"))
            self.assertLessEqual(runner.budget_exposure(after), 30)
            reviewed = next(
                b for b in after["batches"] if b["local_id"] == argon["local_id"]
            )
            self.assertEqual(reviewed["successful_requests_preserved"], 191)
            self.assertEqual(reviewed["status"], "reviewed_provider_block")
            self.assertEqual(
                sum(s["next_turn"] for s in after["conversations"].values()), 191
            )
            self.assertEqual(
                sum(
                    request["metadata"]["key"] == block_key
                    for p in transport.submissions
                    for request in p
                ),
                1,
            )
            self.assertAlmostEqual(
                after["usage"]["gemini"]["cost_usd"], estimated_success_cost
            )
            self.assertEqual(
                after["recovery_journal"][0]["original_blocker"]["type"],
                "paid_result_requires_review",
            )


if __name__ == "__main__":
    unittest.main()
