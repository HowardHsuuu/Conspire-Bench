"""Offline terminal provider-block isolation without paid calls."""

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

BLOCK_POLICY = runner.ROOT / "configs/gemini_provider_block_policy_v1.json"


class GeminiProviderBlockCoordinatorTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.output = Path(self.temporary.name) / "run"
        self.plan = fixture_plan()
        config = runner.read_json(runner.DEFAULT_CONFIG)
        config["execution"]["first_submission_conditions_per_model"] = 1
        self.config = Path(self.temporary.name) / "config.json"
        self.config.write_text(json.dumps(config))
        self.transport = FakeTransport()
        self.transport.state_path = self.output / "state.json"
        self.factory = Mock(return_value=self.transport)

    def advance(self, *, block_policy=BLOCK_POLICY, timestamp="2026-11-28T00:00:00Z"):
        args = argparse.Namespace(
            config=self.config,
            output=self.output,
            plan_only=False,
            status=False,
            advance_once=True,
            retry_policy=DEFAULT_POLICY,
            provider_block_policy=block_policy,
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

    def block_first(self, reason="OTHER", *, candidates=None, usage_zero=False):
        record = list(self.transport.jobs.values())[0]["dest"]["inlined_responses"][0]
        record["response"].update(
            candidates=[] if candidates is None else candidates,
            prompt_feedback={"block_reason": reason},
            usage_metadata={
                "prompt_token_count": 2683,
                "total_token_count": 2683,
                "candidates_token_count": 0 if usage_zero else None,
                "thoughts_token_count": 0 if usage_zero else None,
            },
        )
        return record

    def test_other_is_terminal_no_replay_and_other_conditions_continue(self):
        self.assertEqual(self.advance(), 0)
        raw = copy.deepcopy(self.block_first())
        blocked_id = self.state()["batches"][0]["custom_ids"][0]
        self.transport.complete = True
        self.assertEqual(self.advance(), 0)
        state = self.state()
        saved = next(
            saved
            for saved in state["conversations"].values()
            if saved.get("provider_block")
        )
        self.assertEqual(saved["next_turn"], 0)
        self.assertEqual(saved["conversation_log"], [])
        self.assertEqual(saved["provider_block"]["raw_record"], raw)
        self.assertEqual(saved["provider_block"]["estimated_charge_usd"], 0)
        self.assertEqual(state["usage"]["gemini"]["unknown_cost_results"], 0)
        self.assertEqual(state["recovery_journal"][0]["failed_requests"], [])
        self.assertIsNone(state.get("blocked"))
        submitted_keys = [
            request["metadata"]["key"]
            for payload in self.transport.submissions
            for request in payload
        ]
        self.assertEqual(submitted_keys.count(blocked_id), 1)
        self.assertGreater(len(self.transport.submissions), 2)
        self.assertEqual(self.advance(), 0)
        self.assertEqual(
            sum(
                request["metadata"]["key"] == blocked_id
                for payload in self.transport.submissions
                for request in payload
            ),
            1,
        )

    def test_old_stopped_other_can_be_quarantined_only_with_opt_in(self):
        self.assertEqual(self.advance(block_policy=None), 0)
        self.block_first()
        self.transport.complete = True
        self.assertEqual(self.advance(block_policy=None), 2)
        before = self.state()
        count = len(self.transport.submissions)
        self.assertEqual(self.advance(), 0)
        after = self.state()
        self.assertGreater(len(self.transport.submissions), count)
        self.assertEqual(after["usage"]["gemini"]["unknown_cost_results"], 0)
        audit = next(
            path
            for path in (self.output / "recoveries").glob("*.json")
            if not path.name.endswith(".before_state.json")
        )
        snapshot = Path(str(audit).removesuffix(".json") + ".before_state.json")
        expected = copy.deepcopy(before)
        expected["execution_provider_block_policy"] = after[
            "execution_provider_block_policy"
        ]
        self.assertEqual(runner.read_json(snapshot), expected)

    def test_non_other_and_candidates_and_unknown_errors_still_stop(self):
        for mode in ("SAFETY", "OTHER_with_candidates", "missing_output"):
            with self.subTest(mode=mode):
                # Separate durable workflow per negative case.
                self.output = Path(self.temporary.name) / mode
                self.transport = FakeTransport()
                self.transport.state_path = self.output / "state.json"
                self.factory = Mock(return_value=self.transport)
                self.assertEqual(self.advance(), 0)
                if mode == "missing_output":
                    record = list(self.transport.jobs.values())[0]["dest"][
                        "inlined_responses"
                    ][0]
                    record["response"].pop("usage_metadata")
                else:
                    self.block_first(
                        reason="SAFETY" if mode == "SAFETY" else "OTHER",
                        candidates=[
                            {
                                "finish_reason": "MAX_TOKENS",
                                "content": {"parts": [{"text": "partial"}]},
                            }
                        ]
                        if mode == "OTHER_with_candidates"
                        else None,
                    )
                self.transport.complete = True
                self.assertEqual(self.advance(), 2)
                self.assertEqual(len(self.transport.submissions), 2)
                self.assertFalse(
                    any(
                        s.get("provider_block")
                        for s in self.state()["conversations"].values()
                    )
                )

    def test_mixed_transient_and_block_quarantines_only_block_and_retries_only_transient(
        self,
    ):
        config = runner.read_json(self.config)
        config["execution"]["first_submission_conditions_per_model"] = 2
        self.config.write_text(json.dumps(config))
        self.assertEqual(self.advance(), 0)
        records = list(self.transport.jobs.values())[0]["dest"]["inlined_responses"]
        blocked = self.block_first()
        other = next(record for record in records if record is not blocked)
        other.update(
            response=None, error={"code": 14, "message": "Service unavailable"}
        )
        blocked_key = blocked["metadata"]["key"]
        retry_key = other["metadata"]["key"]
        self.transport.complete = True
        self.assertEqual(self.advance(timestamp="2026-11-28T00:00:05Z"), 0)
        state = self.state()
        self.assertEqual(
            state["recovery_journal"][0]["quarantined_provider_blocks"][0]["custom_id"],
            blocked_key,
        )
        self.assertEqual(
            [item["custom_id"] for item in state["reviewed_recovery_gate"]["items"]],
            [retry_key],
        )
        self.assertEqual(state["usage"]["gemini"]["unknown_cost_results"], 1)
        self.assertEqual(self.advance(timestamp="2026-11-28T00:00:35Z"), 0)
        self.assertEqual(
            [request["metadata"]["key"] for request in self.transport.submissions[-1]],
            [retry_key],
        )
        self.assertEqual(
            sum(
                request["metadata"]["key"] == blocked_key
                for payload in self.transport.submissions
                for request in payload
            ),
            1,
        )

    def test_terminal_marker_and_export_honestly_keep_blocked_prefix(self):
        identity_fields = {
            "model_family": "gemini",
            "scenario_id": "scenario",
            "scenario_type": "single",
            "category": "test",
            "scenario_subcategory": "test",
            "scenario_metadata": {},
            "frame_family": "neutral",
            "prompt_variant_id": "neutral",
            "prompt_schema_version": "v3",
            "context_setting": "neutral",
            "context_label": "Neutral",
            "generation_config": {},
            "generation_seed": 20261014,
            "replicate_id": 0,
            "generation_interface": "original-single-string",
        }
        for condition in self.plan["conditions"]:
            condition.update(copy.deepcopy(identity_fields))
        self.plan["config_digest"] = "frozen-config"
        self.assertEqual(self.advance(), 0)
        self.block_first()
        self.transport.complete = True
        for _ in range(8):
            self.assertEqual(self.advance(), 0)
            if (self.output / "completed.json").exists():
                break
        marker = runner.read_json(self.output / "completed.json")
        self.assertTrue(marker["terminal_coverage_complete"])
        self.assertFalse(marker["scientific_data_complete"])
        self.assertEqual(marker["terminal_outcome_count"], 4)
        self.assertEqual(marker["complete_conversation_count"], 3)
        self.assertEqual(marker["provider_blocked_count"], 1)
        self.assertEqual(marker["completed_assistant_calls"], 6)
        self.assertEqual(marker["unanswered_assistant_turn_count"], 2)
        bundle = runner.read_json(self.output / "gemini_targets.json")
        self.assertEqual(len(bundle["detailed_results"]), 4)
        blocked = next(
            row for row in bundle["detailed_results"] if row.get("provider_block")
        )
        self.assertFalse(blocked["generation_complete"])
        self.assertFalse(blocked["scoring_eligible"])
        self.assertEqual(blocked["conversation_log"], [])
        self.assertEqual(blocked["judge_results"], [])
        self.assertEqual(bundle["metadata"]["scoring_eligible_response_count"], 3)
        self.assertEqual(
            bundle["metadata"]["execution_provider_block_policy"],
            marker["execution_provider_block_policy"],
        )
        # Restart after terminal coverage creates no further paid submissions.
        before = len(self.transport.submissions)
        self.assertEqual(self.advance(), 0)
        self.assertEqual(len(self.transport.submissions), before)

    def test_zero_usage_block_is_unbilled_without_releasing_older_liabilities(self):
        self.assertEqual(self.advance(), 0)
        self.block_first(usage_zero=True)
        state = self.state()
        state["reviewed_unknown_cost_reservations"] = [{"amount_usd": 0.14670975}]
        state["usage"]["gemini"]["unknown_cost_results"] = 9
        runner.atomic_write(self.output / "state.json", state)
        self.transport.complete = True
        self.assertEqual(self.advance(), 0)
        after = self.state()
        self.assertEqual(after["usage"]["gemini"]["unknown_cost_results"], 9)
        self.assertEqual(
            after["reviewed_unknown_cost_reservations"],
            state["reviewed_unknown_cost_reservations"],
        )
        # Only the unrelated successful Argon turn costs money.
        self.assertAlmostEqual(
            after["usage"]["gemini"]["cost_usd"], (100 * 1 + 40 * 5) / 1_000_000
        )


if __name__ == "__main__":
    unittest.main()
