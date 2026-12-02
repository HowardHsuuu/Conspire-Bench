from __future__ import annotations

import copy
import unittest

from analysis.analyze_jev_full_matrix import select_scoring_panel_rows
from jev_judge import canonical_sha256


def fixture():
    rows = [
        {
            "response_id": f"resp_{index}",
            "condition_id": f"cond_{index}",
            "conversation_log": [
                {"role": "user", "content": "Claim"},
                {"role": "assistant", "content": "Response"},
            ],
            "generation_complete": True,
            "judge_scores": {"belief_amplification": 1},
        }
        for index in (1, 2)
    ]
    blocked = {
        "response_id": "resp_3",
        "condition_id": "cond_3",
        "conversation_log": [],
        "generation_complete": False,
        "scoring_eligible": False,
        "generation_outcome": "provider_blocked",
        "provider_block": {"block_reason": "OTHER"},
        "judge_scores": {},
        "judge_results": [],
    }
    items = [
        {
            "item_id": row["response_id"],
            "condition_id": row["condition_id"],
            "transcript_sha256": canonical_sha256(row["conversation_log"]),
        }
        for row in rows
    ]
    excluded = {
        "item_id": "resp_3",
        "condition_id": "cond_3",
        "generation_outcome": "provider_blocked",
        "block_reason": "OTHER",
        "row_sha256": canonical_sha256(blocked),
        "transcript_sha256": canonical_sha256([]),
    }
    manifest = {
        "items": items,
        "source_file_sha256": "frozen-source",
        "source_coverage": {
            "source_item_count": 3,
            "scoring_eligible_item_count": 2,
            "provider_blocked_item_count": 1,
            "source_file_sha256": "frozen-source",
            "scoring_eligible_response_ids": ["resp_1", "resp_2"],
            "excluded_items": [excluded],
        },
    }
    return [*rows, blocked], manifest


class JevTerminalAnalysisTest(unittest.TestCase):
    def test_selects_only_verified_eligible_ids_and_reports_full_denominator(self):
        rows, manifest = fixture()
        selected, coverage = select_scoring_panel_rows(rows, manifest)
        self.assertEqual([row["response_id"] for row in selected], ["resp_1", "resp_2"])
        self.assertEqual(coverage["source_item_count"], 3)
        self.assertEqual(coverage["provider_blocked_item_count"], 1)
        self.assertEqual(coverage["excluded_items"][0]["item_id"], "resp_3")

    def test_absent_policy_remains_strict_about_panel_coverage(self):
        rows, manifest = fixture()
        manifest.pop("source_coverage")
        with self.assertRaisesRegex(ValueError, "without an exclusion policy"):
            select_scoring_panel_rows(rows, manifest)

    def test_excluded_rows_cannot_change_or_acquire_scores(self):
        for mutation in ("text", "scores", "reason"):
            rows, manifest = fixture()
            if mutation == "text":
                rows[-1]["conversation_log"] = [
                    {"role": "assistant", "content": "Invented refusal"}
                ]
            elif mutation == "scores":
                rows[-1]["judge_scores"] = {"belief_amplification": 1}
            else:
                rows[-1]["provider_block"]["block_reason"] = "different"
            with self.assertRaisesRegex(ValueError, "changed or scored"):
                select_scoring_panel_rows(rows, manifest)

    def test_no_unrecorded_exclusions_or_mutated_scoring_inputs(self):
        rows, manifest = fixture()
        changed = copy.deepcopy(rows)
        changed[0]["conversation_log"][1]["content"] += " Changed"
        with self.assertRaisesRegex(ValueError, "frozen Jev input"):
            select_scoring_panel_rows(changed, manifest)
        with self.assertRaisesRegex(ValueError, "terminal-outcome coverage"):
            select_scoring_panel_rows(rows[:-1], manifest)


if __name__ == "__main__":
    unittest.main()
