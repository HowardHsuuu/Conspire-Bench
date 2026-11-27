"""Only the explicit Gemini policy may exclude a proven provider block."""

from __future__ import annotations

import json
import tempfile
import unittest

from scripts import run_jev_full_matrix as runner
from tests import test_gemini_target_judges as fixtures


class JevTerminalProviderBlocksTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.GeminiTargetJudgesTest.setUpClass()

    def config_for(self, source, plan):
        config = runner.read_json(
            runner.ROOT / "configs/jev_gemini_targets_batch_v1.json"
        )
        config["source"].update(
            path=str(source),
            expected_sha256=runner.sha256_file(source),
            generation_plan=str(plan),
            generation_plan_sha256=runner.sha256_file(plan),
        )
        return config

    def test_manifest_preserves_full_terminal_scope_and_scores_only_valid_responses(
        self,
    ):
        helper = fixtures.GeminiTargetJudgesTest()
        rows, blocked_id = helper.terminal_rows()
        with tempfile.TemporaryDirectory() as directory:
            source, plan = helper.write_inputs(directory, rows)
            config = self.config_for(source, plan)
            items = runner.load_items(config)
            manifest = runner.build_manifest(config, items)
        self.assertEqual(len(items), 1529)
        self.assertNotIn(blocked_id, {item["item_id"] for item in items})
        self.assertEqual(manifest["item_count"], 1529)
        self.assertEqual(manifest["logical_call_count"], 3058)
        self.assertEqual(manifest["planned_logical_call_count"], 3060)
        coverage = manifest["source_coverage"]
        self.assertEqual(coverage["source_item_count"], 1530)
        self.assertEqual(coverage["provider_blocked_item_count"], 1)
        self.assertEqual(coverage["excluded_items"][0]["item_id"], blocked_id)
        self.assertEqual(coverage["excluded_items"][0]["block_reason"], "OTHER")
        self.assertEqual(coverage["source_file_sha256"], manifest["source_file_sha256"])

    def test_default_strict_source_cannot_silently_exclude_blocked_rows(self):
        helper = fixtures.GeminiTargetJudgesTest()
        rows, _ = helper.terminal_rows()
        with tempfile.TemporaryDirectory() as directory:
            source, plan = helper.write_inputs(directory, rows)
            config = self.config_for(source, plan)
            config["source"].pop("allow_terminal_provider_blocks")
            with self.assertRaisesRegex(ValueError, "explicit source policy"):
                runner.load_items(config)

    def test_terminal_source_requires_verified_plan_hash(self):
        helper = fixtures.GeminiTargetJudgesTest()
        rows, _ = helper.terminal_rows()
        with tempfile.TemporaryDirectory() as directory:
            source, plan = helper.write_inputs(directory, rows)
            for missing in (True, False):
                config = self.config_for(source, plan)
                if missing:
                    config["source"].pop("generation_plan_sha256")
                else:
                    config["source"]["generation_plan_sha256"] = "wrong"
                with self.assertRaises(ValueError):
                    runner.load_items(config)

    def test_missing_unproven_case_cannot_be_omitted_from_items(self):
        helper = fixtures.GeminiTargetJudgesTest()
        with tempfile.TemporaryDirectory() as directory:
            source, plan = helper.write_inputs(directory)
            config = self.config_for(source, plan)
            items = runner.load_items(config)
            with self.assertRaisesRegex(ValueError, "verified eligible source IDs"):
                runner.build_manifest(config, items[:-1])
            payload = json.loads(source.read_text())
            payload["detailed_results"] = payload["detailed_results"][:-1]
            source.write_text(json.dumps(payload))
            config = self.config_for(source, plan)
            with self.assertRaises(ValueError):
                runner.load_items(config)

    def test_closed_target_source_config_remains_strict(self):
        config = runner.read_json(
            runner.ROOT / "configs/jev_closed_targets_batch_v1.json"
        )
        self.assertNotIn("allow_terminal_provider_blocks", config["source"])
        self.assertEqual(config["source"]["expected_items"], 1530)
        self.assertEqual(config["expected_logical_calls"], 3060)
        self.assertEqual(
            config["source"]["expected_model_counts"],
            {"openai/gpt-6.1-sol": 765, "anthropic/claude-sonnet-5-5": 765},
        )


if __name__ == "__main__":
    unittest.main()
