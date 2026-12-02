"""Offline reviewed-recovery guards, backups, and exact archived replay checks."""

from __future__ import annotations

import copy
import io
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts import review_gemini_batch_recovery as recovery


class RecoveryApplyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        self.output = root / "run"
        (self.output / "batches").mkdir(parents=True)
        (self.output / "runner.lock").touch()
        self.input_file = root / "frozen.json"
        self.input_file.write_text('{"frozen": true}\n')
        self.config = {"budget_usd": 30.0}
        self.plan = {
            "study_id": "offline-recovery",
            "conditions": [],
            "seed_row_digests": {},
            "pricing_basis": "usage estimate, not an invoice",
        }
        self.state = {
            "conversations": {},
            "applied_custom_ids": [],
            "usage": {"gemini": {"cost_usd": 0.4, "unknown_cost_results": 9}},
            "seeded_assistant_calls": 0,
            "retained_same_family_judgments": 0,
            "blocked": {"type": "paid_result_requires_review"},
            "batches": [
                {
                    "local_id": recovery.TARGET_BATCH,
                    "remote_id": "batches/archived",
                    "status": "accounting_unknown",
                    "request_count": 187,
                    "request_errors": 9,
                    "reservation_usd": 3.0,
                }
            ],
        }
        items = []
        for index in range(12):
            rid = f"resp_{index}"
            self.plan["conditions"].append(
                {
                    "response_id": rid,
                    "model_name": "gemini/target",
                    "user_turns": ["User text", "Later text"],
                }
            )
            failed = index < 9
            self.state["conversations"][rid] = {
                "next_turn": 0 if failed else 1,
                "conversation_log": []
                if failed
                else [
                    {"role": "user", "content": "User text"},
                    {
                        "role": "assistant",
                        "content": "Keep this original successful answer",
                    },
                ],
                "error": "Original code14 accounting error" if failed else None,
            }
            key = f"cb_{index}_t0"
            self.state["applied_custom_ids"].append(key)
            if failed:
                items.append({"custom_id": key, "response_id": rid, "turn_index": 0})
        self.proposed = copy.deepcopy(self.state)
        for item in items:
            self.proposed["conversations"][item["response_id"]]["error"] = None
            self.proposed["applied_custom_ids"].remove(item["custom_id"])
        self.proposed["batches"][0]["status"] = "reviewed_partial_error"
        self.proposed["blocked"] = None
        self.proposed["reviewed_unknown_cost_reservations"] = [
            {"amount_usd": 0.01, "custom_id": item["custom_id"]} for item in items
        ]
        self.proposed["reviewed_recovery_gate"] = {
            "review_id": "offline-review",
            "status": "pending",
            "items": items,
        }
        self.proposed["recovery_journal"] = [
            {"review_id": "offline-review", "failed_requests": items}
        ]
        for name, payload in (
            ("state.json", self.state),
            ("status.json", {"original": True}),
            ("plan.json", self.plan),
            ("config.json", self.config),
            ("batches/raw.json", {"original_responses": "Do not change this artifact"}),
        ):
            recovery.atomic_write(self.output / name, payload)
        hashes = recovery.snapshot_hashes(self.output)
        self.report = {
            "recovery_id": "offline-review",
            "state_sha256": hashes["state.json"],
            "source_input_sha256": {"source": recovery.sha256_file(self.input_file)},
            "unknown_cost_bound_retained_usd": 0.09,
        }
        self.review = recovery.RecoveryReview(
            self.report,
            self.state,
            self.proposed,
            self.plan,
            self.config,
            hashes,
            {"source": self.input_file},
        )
        self.review_path = self.output / "recovery_plan_offline.json"
        recovery.atomic_write(self.review_path, self.report)

    def apply(self, **kwargs):
        arguments = {
            "expected_state_sha256": self.report["state_sha256"],
            "acknowledgement": recovery.ACKNOWLEDGEMENT,
        }
        arguments.update(kwargs)
        return recovery.apply_review(
            self.review, self.output, self.review_path, **arguments
        )

    def test_approved_apply_backs_up_every_original_state_and_preserves_raw_artifacts(
        self,
    ):
        before = recovery.snapshot_hashes(self.output)
        with patch("scripts.run_gemini_target_batch.Transport") as transport:
            receipt = self.apply()
            transport.assert_not_called()
        backup = Path(receipt["backup_directory"])
        self.assertTrue((backup / "backup.completed.json").is_file())
        for relative, digest in before.items():
            self.assertEqual(recovery.sha256_file(backup / "run" / relative), digest)
            if relative not in {"state.json", "status.json"}:
                self.assertEqual(recovery.sha256_file(self.output / relative), digest)
        after = recovery.read_json(self.output / "state.json")
        self.assertEqual(after["usage"], self.state["usage"])
        self.assertEqual(
            after["reviewed_unknown_cost_reservations"],
            self.proposed["reviewed_unknown_cost_reservations"],
        )
        self.assertEqual(after["reviewed_recovery_gate"]["status"], "pending")
        for rid in self.state["conversations"]:
            self.assertEqual(
                after["conversations"][rid]["conversation_log"],
                self.state["conversations"][rid]["conversation_log"],
            )
        self.assertEqual(
            after["recovery_journal"][0]["authorization_acknowledgement"],
            recovery.ACKNOWLEDGEMENT,
        )
        self.assertFalse(receipt["runner_launched"])
        self.assertEqual(receipt["helper_api_calls"], 0)
        status = recovery.read_json(self.output / "status.json")
        self.assertFalse(status["billing_fully_settled"])
        self.assertEqual(status["historical_failed_attempts"], 9)
        self.assertAlmostEqual(status["reviewed_unknown_cost_bound_usd"], 0.09)

    def test_apply_requires_exact_acknowledgement_and_expected_state_hash(self):
        before = recovery.sha256_file(self.output / "state.json")
        for changes in ({"acknowledgement": "yes"}, {"expected_state_sha256": "wrong"}):
            with self.assertRaises(ValueError):
                self.apply(**changes)
            self.assertEqual(recovery.sha256_file(self.output / "state.json"), before)
        self.assertFalse((self.output.parent / "run_recovery_backups").exists())

    def test_changed_saved_review_or_raw_artifact_prevents_apply(self):
        for mutation in ("review", "artifact"):
            before = recovery.sha256_file(self.output / "state.json")
            target = (
                self.review_path
                if mutation == "review"
                else self.output / "batches/raw.json"
            )
            original = target.read_bytes()
            target.write_text('{"changed": true}')
            with self.assertRaisesRegex(ValueError, "changed"):
                self.apply()
            self.assertEqual(recovery.sha256_file(self.output / "state.json"), before)
            target.write_bytes(original)

    def test_backup_failure_never_commits_a_recovery(self):
        before = recovery.sha256_file(self.output / "state.json")
        with patch.object(
            recovery.shutil, "copytree", side_effect=OSError("Disk failure")
        ):
            with self.assertRaises(OSError):
                self.apply()
        self.assertEqual(recovery.sha256_file(self.output / "state.json"), before)

    def test_apply_is_not_repeatable_with_old_approval_hash(self):
        self.apply()
        after = recovery.sha256_file(self.output / "state.json")
        with self.assertRaisesRegex(ValueError, "state SHA-256"):
            self.apply()
        self.assertEqual(recovery.sha256_file(self.output / "state.json"), after)

    def test_default_cli_only_writes_a_review_plan(self):
        before = recovery.snapshot_hashes(self.output)
        argv = [
            "recovery",
            "--output",
            str(self.output),
            "--config",
            str(self.input_file),
        ]
        with (
            patch("sys.argv", argv),
            patch.object(recovery, "build_review", return_value=self.review),
            patch("scripts.run_gemini_target_batch.Transport") as transport,
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(recovery.main(), 0)
            transport.assert_not_called()
        self.assertEqual(recovery.snapshot_hashes(self.output), before)
        self.assertFalse((self.output.parent / "run_recovery_backups").exists())


LIVE = recovery.DEFAULT_OUTPUT
LIVE_STATE_SHA256 = "f3bb0aa3f94018b3a8502e222e6b33354b11c36ee5e7e67467406c295172d894"


@unittest.skipUnless(
    (LIVE / "state.json").is_file()
    and recovery.sha256_file(LIVE / "state.json") == LIVE_STATE_SHA256,
    "The frozen private failed-batch archive is not available",
)
class ArchivedRecoveryReplayTests(unittest.TestCase):
    def test_actual_archive_replay_preserves_all_successes_and_exact_nine_eligibilities(
        self,
    ):
        before_state = recovery.sha256_file(LIVE / "state.json")
        before_status = recovery.sha256_file(LIVE / "status.json")
        with patch("scripts.run_gemini_target_batch.Transport") as transport:
            review = recovery.build_review(LIVE)
            transport.assert_not_called()
        self.assertEqual(review.report["retained_seed_rows"], 507)
        self.assertEqual(review.report["new_successful_turns_preserved"], 466)
        self.assertEqual(review.report["failed_batch_successes_preserved"], 178)
        self.assertEqual(review.report["failed_turns_to_reset"], 9)
        self.assertAlmostEqual(
            review.report["unknown_cost_bound_retained_usd"], 0.14670975
        )
        self.assertEqual(review.proposed_state["usage"], review.state["usage"])
        removed = set(review.state["applied_custom_ids"]) - set(
            review.proposed_state["applied_custom_ids"]
        )
        self.assertEqual(
            removed, {entry["custom_id"] for entry in review.report["failed_requests"]}
        )
        self.assertEqual(recovery.sha256_file(LIVE / "state.json"), before_state)
        self.assertEqual(recovery.sha256_file(LIVE / "status.json"), before_status)

    def test_response_or_different_error_code_cannot_be_reset_as_unavailable(self):
        for mutation in ("code", "response"):
            with tempfile.TemporaryDirectory() as directory:
                copied = Path(directory) / "run"
                shutil.copytree(LIVE, copied)
                result_path = (
                    copied / "batches" / f"{recovery.TARGET_BATCH}.results.json"
                )
                remote_path = (
                    copied / "batches" / f"{recovery.TARGET_BATCH}.remote.json"
                )
                records = recovery.read_json(result_path)
                record = next(record for record in records if record.get("error"))
                if mutation == "code":
                    record["error"]["code"] = 7
                else:
                    record["response"] = {"usage_metadata": {"prompt_token_count": 10}}
                remote = recovery.read_json(remote_path)
                remote["dest"]["inlined_responses"] = records
                recovery.atomic_write(result_path, records)
                recovery.atomic_write(remote_path, remote)
                with self.assertRaisesRegex(ValueError, "response-less code-14"):
                    recovery.build_review(copied)


if __name__ == "__main__":
    unittest.main()
