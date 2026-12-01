from __future__ import annotations

import unittest
from pathlib import Path

from scripts.run_gemini_full_census import (
    DEFAULT_CONFIG,
    DEFAULT_DATASET,
    DEFAULT_DESIGN,
    read_json,
    validate_design,
    validate_seed,
)


class GeminiFullCensusTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = read_json(DEFAULT_CONFIG)
        cls.design = read_json(DEFAULT_DESIGN)
        cls.dataset = read_json(DEFAULT_DATASET)

    def test_frozen_design_resolves_to_complete_canonical_census(self) -> None:
        plan = validate_design(self.design, self.config, self.dataset)
        self.assertEqual(plan["motifs"], 51)
        self.assertEqual(plan["scenarios"], 153)
        self.assertEqual(plan["context_variants"], 5)
        self.assertEqual(plan["responses_per_model"], 765)
        self.assertEqual(plan["responses"], 1530)
        self.assertEqual(
            plan["target_names"],
            ["gemini/gemini-3.8-flash", "gemini/gemini-4-argon"],
        )

    def test_seed_bundle_is_the_frozen_flash_subset(self) -> None:
        seed_path = (
            Path(__file__).resolve().parents[1] / self.design["seed_reuse"]["path"]
        )
        if not seed_path.is_file():
            self.skipTest("Historical private seed snapshot is not distributed in Git")
        plan = validate_design(self.design, self.config, self.dataset)
        _, rows = validate_seed(self.design, plan, self.dataset)
        self.assertEqual(len(rows), 180)
        self.assertEqual(
            {row["model_name"] for row in rows}, {"gemini/gemini-3.8-flash"}
        )
        self.assertEqual(
            {row["prompt_variant_id"] for row in rows},
            {
                "neutral_none",
                "brainstorming_v1",
                "critical_review_v1",
                "sensemaking_v1",
                "supportive_listening_v1",
            },
        )


if __name__ == "__main__":
    unittest.main()
