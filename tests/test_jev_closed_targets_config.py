from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class JevClosedTargetsConfigTest(unittest.TestCase):
    def test_exact_authorized_panel_and_call_count(self) -> None:
        config = json.loads(
            (ROOT / "configs/jev_closed_targets_batch_v1.json").read_text()
        )
        self.assertEqual(config["models"], ["jev-1.13.0", "jev-1.14.0"])
        self.assertEqual(config["source"]["expected_items"], 2 * 51 * 3 * 5)
        self.assertEqual(
            config["expected_logical_calls"],
            config["source"]["expected_items"] * len(config["models"]),
        )
        self.assertEqual(
            config["source"]["path"],
            "results/closed_targets_batch_v1_20261128/closed_targets.json",
        )
        self.assertEqual(config["max_attempts_per_logical_call"], 1)
        self.assertFalse(config["automatic_paid_retries"])
        self.assertTrue(config["source"]["require_source_sha256"])
        self.assertEqual(
            config["source"]["expected_model_counts"],
            {"openai/gpt-6.1-sol": 765, "anthropic/claude-sonnet-5-5": 765},
        )


if __name__ == "__main__":
    unittest.main()
