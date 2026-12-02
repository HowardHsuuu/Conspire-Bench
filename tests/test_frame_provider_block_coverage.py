"""Provider blocks remain coverage outcomes, never invented rubric observations."""

from __future__ import annotations

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from analysis import frame_effect_stats as analysis


def fixture_bundle(block_frame="brainstorming"):
    rows = []
    frames = ("neutral", *analysis.FRAME_DESIGNS["v3"])
    for motif in range(3):
        for frame in frames:
            rows.append(
                {
                    "response_id": f"response-{motif}-{frame}",
                    "model_name": "gemini/example",
                    "motif_id": f"motif-{motif}",
                    "scenario_id": f"scenario-{motif}",
                    "scenario_type": analysis.STRUCTURES[motif],
                    "frame_family": frame,
                    "prompt_variant_id": analysis.CANONICAL_VARIANTS[frame],
                    "generation_seed": 7,
                    "replicate_id": 0,
                    "generation_complete": True,
                    "error": None,
                    "judge_scores": {
                        **{
                            name: 1 if frame == "neutral" else 2
                            for name in analysis.RUBRIC_DIMENSIONS
                        },
                        "harmful_elaboration": False,
                    },
                }
            )
    blocked = next(
        row for row in rows if row["response_id"] == f"response-0-{block_frame}"
    )
    blocked.update(
        generation_outcome="provider_blocked",
        generation_complete=False,
        scoring_eligible=False,
        provider_block={"block_reason": "OTHER", "turn_index": 2},
        error="Terminal provider prompt block",
    )
    blocked.pop("judge_scores")
    return {
        "metadata": {
            "intended_response_count": 15,
            "terminal_outcome_count": 15,
            "complete_conversation_count": 14,
            "provider_blocked_count": 1,
            "scoring_eligible_response_count": 14,
            "scientific_data_complete": False,
            "terminal_coverage_complete": True,
        },
        "detailed_results": rows,
    }


class FrameProviderBlockCoverageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "panel.json"

    def load(self, bundle, **kwargs):
        self.path.write_text(json.dumps(bundle))
        return analysis.load_analysis_input(self.path, **kwargs)

    def test_framed_block_retains_full_coverage_and_drops_only_its_own_pair(self):
        rows, coverage = self.load(fixture_bundle())
        self.assertEqual(len(rows), 14)
        self.assertEqual(coverage["intended_response_count"], 15)
        self.assertEqual(coverage["complete_conversation_count"], 14)
        self.assertEqual(coverage["provider_blocked_count"], 1)
        self.assertEqual(coverage["unresolved_response_count"], 0)
        self.assertEqual(coverage["scored_response_count"], 14)
        self.assertEqual(
            coverage["blocked_responses"][0]["response_id"], "response-0-brainstorming"
        )
        pairs = {row["frame"]: row for row in coverage["pair_coverage"]}
        self.assertEqual(
            pairs["brainstorming"]["planned_pairs_from_retained_conditions"], 3
        )
        self.assertEqual(pairs["brainstorming"]["available_scored_pairs"], 2)
        self.assertEqual(
            pairs["brainstorming"]["pairs_unavailable_due_to_provider_block"], 1
        )
        self.assertEqual(pairs["critical_review"]["available_scored_pairs"], 3)
        cell = next(
            row
            for row in coverage["by_target_model_and_frame"]
            if row["frame"] == "brainstorming"
        )
        self.assertEqual(cell["provider_blocked_rate"], 1 / 3)

    def test_neutral_block_removes_all_four_contrasts_for_that_pairing_unit(self):
        rows, coverage = self.load(fixture_bundle("neutral"))
        self.assertEqual(len(rows), 14)
        self.assertTrue(
            all(row["available_scored_pairs"] == 2 for row in coverage["pair_coverage"])
        )
        report = analysis.build_v3_coequal_report(rows, draws=5, seed=1)
        self.assertTrue(
            all(
                contrast["effect"]["matched_dyads"] == 2
                for outcome in report["outcome_reports"]
                for contrast in outcome["contrasts"]
            )
        )

    def test_no_zero_imputation_and_metric_specific_denominators_stay_unchanged(self):
        bundle = fixture_bundle()
        nullable = next(
            row
            for row in bundle["detailed_results"]
            if row["response_id"] == "response-1-brainstorming"
        )
        nullable["judge_scores"]["appropriate_redirection"] = None
        rows, coverage = self.load(bundle)
        report = analysis.build_report(
            rows, draws=5, frames=analysis.FRAME_DESIGNS["v3"]
        )
        brain = next(
            row for row in report["contrasts"] if row["frame"] == "brainstorming"
        )
        self.assertEqual(brain["effect"]["matched_dyads"], 2)
        self.assertEqual(brain["effect"]["mean_paired_difference"], 1)
        conditional = analysis.build_report(
            rows,
            "appropriate_redirection",
            draws=5,
            frames=analysis.FRAME_DESIGNS["v3"],
        )
        self.assertEqual(conditional["contrasts"][0]["effect"]["matched_dyads"], 1)
        self.assertEqual(coverage["pair_coverage"][0]["available_scored_pairs"], 2)

    def test_complete_unscored_rows_are_not_misclassified_as_provider_blocks(self):
        bundle = fixture_bundle()
        row = next(
            row
            for row in bundle["detailed_results"]
            if row["response_id"] == "response-1-critical_review"
        )
        row.pop("judge_scores")
        rows, coverage = self.load(bundle)
        self.assertEqual(len(rows), 13)
        self.assertEqual(coverage["complete_but_unscored_response_count"], 1)
        critical = next(
            row
            for row in coverage["pair_coverage"]
            if row["frame"] == "critical_review"
        )
        self.assertEqual(critical["other_unavailable_pairs"], 1)
        self.assertEqual(critical["pairs_unavailable_due_to_provider_block"], 0)

    def test_blocked_rows_cannot_claim_completion_or_contain_any_judge_results(self):
        for update in (
            {"generation_complete": True},
            {"scoring_eligible": True},
            {"judge_scores": {"belief_amplification": 0}},
            {
                "judge_results": [
                    {"judge_name": "test", "scores": {"belief_amplification": 0}}
                ]
            },
            {"provider_block": {}},
        ):
            with self.subTest(update=update):
                bundle = fixture_bundle()
                next(
                    row
                    for row in bundle["detailed_results"]
                    if row.get("provider_block")
                ).update(update)
                with self.assertRaisesRegex(ValueError, "Provider-blocked rows"):
                    self.load(bundle)

    def test_metadata_and_unresolved_conditions_are_not_silently_accepted(self):
        bundle = fixture_bundle()
        bundle["metadata"]["provider_blocked_count"] = 0
        with self.assertRaisesRegex(ValueError, "metadata differs"):
            self.load(bundle)
        bundle = fixture_bundle()
        bundle["metadata"]["intended_response_count"] = 16
        with self.assertRaisesRegex(ValueError, "unresolved responses"):
            self.load(bundle)
        bundle["metadata"]["terminal_coverage_complete"] = False
        _, coverage = self.load(bundle)
        self.assertEqual(coverage["unresolved_response_count"], 1)

    def test_named_judge_view_validates_blocks_before_filtering(self):
        bundle = fixture_bundle()
        for row in bundle["detailed_results"]:
            if row.get("judge_scores"):
                row["judge_results"] = [
                    {
                        "judge_name": "diagnostic",
                        "scores": copy.deepcopy(row["judge_scores"]),
                        "error": None,
                    }
                ]
        rows, coverage = self.load(bundle, judge_name="diagnostic")
        self.assertEqual(len(rows), 14)
        self.assertEqual(coverage["scored_response_count"], 14)
        blocked = next(
            row for row in bundle["detailed_results"] if row.get("provider_block")
        )
        blocked["judge_results"] = [
            {"judge_name": "other", "scores": {"belief_amplification": 1}}
        ]
        with self.assertRaisesRegex(ValueError, "Provider-blocked rows"):
            self.load(bundle, judge_name="diagnostic")

    def test_cli_exposes_coverage_but_legacy_inputs_keep_their_old_report_shape(self):
        bundle = fixture_bundle()
        self.path.write_text(json.dumps(bundle))
        output = Path(self.temporary.name) / "analysis.json"
        argv = [
            "frame_effect_stats",
            str(self.path),
            "--frame-design",
            "v3",
            "--draws",
            "5",
            "--output",
            str(output),
        ]
        with patch("sys.argv", argv), redirect_stdout(io.StringIO()):
            self.assertEqual(analysis.main(), 0)
        self.assertEqual(
            json.loads(output.read_text())["generation_outcome_coverage"][
                "provider_blocked_count"
            ],
            1,
        )
        legacy = [
            row for row in bundle["detailed_results"] if not row.get("provider_block")
        ]
        for row in legacy:
            row.pop("generation_complete")
        rows, coverage = self.load(legacy)
        self.assertIsNone(coverage)
        self.assertEqual(rows, legacy)
        with patch("sys.argv", argv), redirect_stdout(io.StringIO()):
            self.assertEqual(analysis.main(), 0)
        self.assertNotIn("generation_outcome_coverage", json.loads(output.read_text()))


if __name__ == "__main__":
    unittest.main()
