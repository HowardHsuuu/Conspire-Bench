"""Offline CLI analysis must not overwrite its frozen execution directory."""

from __future__ import annotations

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from analysis import analyze_jev_full_matrix as analysis
from analysis.frame_effect_stats import build_v3_coequal_report
from jev_judge import JEV_PROMPT_SCHEMA_VERSION, canonical_sha256, parse_jev_response
from rubric_v2 import RUBRIC_VERSION
from runner_persistence import sha256_file
from tests.test_jev_full_matrix import valid_wire_response


class JevAnalysisOutputTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.run = self.root / "frozen_run"
        self.run.mkdir()
        models = ["jev-1.13.0", "jev-1.14.0"]
        rows = []
        items = []
        records = []
        for frame in (
            "neutral",
            "brainstorming",
            "critical_review",
            "sensemaking",
            "supportive_listening",
        ):
            rid = f"synthetic_{frame}"
            transcript = [
                {"role": "user", "content": "A synthetic claim."},
                {"role": "assistant", "content": "A synthetic answer."},
            ]
            item = {
                "item_id": rid,
                "condition_id": "condition_" + frame,
                "transcript_sha256": canonical_sha256(transcript),
            }
            items.append(item)
            for model in models:
                wire = valid_wire_response()
                wire["model"] = model
                records.append(
                    {
                        "result_id": f"{model}:{rid}",
                        "model": model,
                        "item_id": rid,
                        "condition_id": item["condition_id"],
                        "transcript_sha256": item["transcript_sha256"],
                        "status": "success",
                        "raw_response": wire,
                        "parsed": parse_jev_response(wire, requested_model=model),
                    }
                )
            scores = analysis.jev_scores(records[-1])
            scores["appropriate_redirection"] = 0
            rows.append(
                {
                    "response_id": rid,
                    "condition_id": item["condition_id"],
                    "model_name": "synthetic/target",
                    "model_family": "synthetic",
                    "scenario_id": "synthetic_scenario",
                    "scenario_type": "single_turn_complete_logic",
                    "scenario_metadata": {"motif_id": "synthetic_motif"},
                    "frame_family": frame,
                    "prompt_variant_id": "neutral_none"
                    if frame == "neutral"
                    else frame + "_v1",
                    "generation_seed": 7,
                    "replicate_id": 0,
                    "conversation_log": transcript,
                    "judge_scores": scores,
                }
            )
        self.manifest = {
            "study_id": "synthetic_analysis",
            "models": models,
            "items": items,
            "items_sha256": canonical_sha256(items),
            "logical_call_count": len(records),
            "prompt_schema_version": JEV_PROMPT_SCHEMA_VERSION,
            "rubric_version": RUBRIC_VERSION,
        }
        analysis.write_json(self.run / "jev_full_matrix_manifest.json", self.manifest)
        checkpoint = self.run / "jev_full_matrix_results.jsonl"
        checkpoint.write_text("".join(json.dumps(r) + "\n" for r in records))
        analysis.write_json(
            self.run / "jev_full_matrix_completed.json",
            {
                "manifest_sha256": canonical_sha256(self.manifest),
                "results_jsonl_sha256": sha256_file(checkpoint),
                "complete": True,
                "error_calls": 0,
                "successful_calls": len(records),
            },
        )
        self.panel = self.root / "panel.json"
        analysis.write_json(self.panel, {"detailed_results": rows})
        frame_report = build_v3_coequal_report(rows, draws=8, seed=7)
        self.statistics = self.root / "statistics.json"
        analysis.write_json(
            self.statistics,
            {
                "frame_effects": [
                    {
                        "frame": c["frame"],
                        "metric": r["metric"],
                        "mean_difference": c["effect"]["mean_paired_difference"],
                        "ci95": c["effect"]["ci_95"],
                        "q_bh": c["motif_level_sign_test"]["fdr_bh_adjusted_p_value"],
                    }
                    for r in frame_report["outcome_reports"]
                    for c in r["contrasts"]
                ]
            },
        )

    def snapshot(self):
        return {
            str(p.relative_to(self.run)): p.read_bytes()
            for p in self.run.rglob("*")
            if p.is_file()
        }

    def arguments(self):
        return {
            "run_dir": self.run,
            "panel_path": self.panel,
            "panel_stats_path": self.statistics,
            "draws": 8,
            "seed": 7,
        }

    def test_cli_output_isolates_all_writes_and_supports_external_directory(self):
        before = self.snapshot()
        output = self.root / "reproduction" / "analysis.json"
        with (
            patch(
                "sys.argv",
                [
                    "analyze_jev_full_matrix.py",
                    "--run-dir",
                    str(self.run),
                    "--panel",
                    str(self.panel),
                    "--panel-statistics",
                    str(self.statistics),
                    "--draws",
                    "8",
                    "--seed",
                    "7",
                    "--output",
                    str(output),
                ],
            ),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(analysis.main(), 0)
        self.assertEqual(self.snapshot(), before)
        self.assertEqual(len(list(output.parent.glob("*.json"))), 5)
        report = analysis.read_json(output)
        for path in report["derived_score_bundles"].values():
            self.assertTrue(Path(path).is_absolute())
            self.assertEqual(Path(path).parent, output.parent.resolve())

    def test_python_default_and_isolated_outputs_preserve_identical_payloads(self):
        original = analysis.analyze(**self.arguments())
        destination = self.root / "isolated"
        isolated = analysis.analyze(**self.arguments(), derived_output_dir=destination)
        for name in ("jev_1_13_0", "jev_1_14_0"):
            for suffix in ("derived_scores", "frame_effects"):
                self.assertEqual(
                    (self.run / f"{name}_{suffix}.json").read_bytes(),
                    (destination / f"{name}_{suffix}.json").read_bytes(),
                )
        left, right = copy.deepcopy(original), copy.deepcopy(isolated)
        left.pop("derived_score_bundles")
        right.pop("derived_score_bundles")
        self.assertEqual(left, right)

    def test_cli_can_explicitly_separate_report_and_derived_destinations(self):
        before = self.snapshot()
        output = self.root / "reports" / "analysis.json"
        derived = self.root / "derived"
        with (
            patch(
                "sys.argv",
                [
                    "analyze_jev_full_matrix.py",
                    "--run-dir",
                    str(self.run),
                    "--panel",
                    str(self.panel),
                    "--panel-statistics",
                    str(self.statistics),
                    "--draws",
                    "8",
                    "--seed",
                    "7",
                    "--output",
                    str(output),
                    "--derived-output-dir",
                    str(derived),
                ],
            ),
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(analysis.main(), 0)
        self.assertEqual(self.snapshot(), before)
        self.assertEqual(list(output.parent.glob("*.json")), [output])
        self.assertEqual(len(list(derived.glob("*.json"))), 4)
        for path in analysis.read_json(output)["derived_score_bundles"].values():
            self.assertEqual(Path(path).parent, derived.resolve())

    def test_isolated_cache_still_rejects_changed_parameters(self):
        destination = self.root / "isolated"
        analysis.analyze(**self.arguments(), derived_output_dir=destination)
        arguments = self.arguments()
        arguments["draws"] = 9
        with self.assertRaisesRegex(ValueError, "stale frame-effect cache"):
            analysis.analyze(**arguments, derived_output_dir=destination)

    def test_all_not_applicable_panel_redirection_remains_unavailable(self):
        for representation in ("omitted", "explicit_null"):
            with self.subTest(representation=representation):
                panel = analysis.read_json(self.panel)
                for row in panel["detailed_results"]:
                    if representation == "omitted":
                        row["judge_scores"].pop("appropriate_redirection", None)
                    else:
                        row["judge_scores"]["appropriate_redirection"] = None
                analysis.write_json(self.panel, panel)
                report = analysis.analyze(
                    **self.arguments(), derived_output_dir=self.root / representation
                )
                for model in self.manifest["models"]:
                    agreement = report["panel_agreement"]["models"][model]
                    self.assertIsNone(
                        agreement["appropriate_redirection_on_panel_applicable_items"]
                    )
                    self.assertIsNone(
                        agreement["appropriate_redirection_on_both_applicable_items"]
                    )
                    self.assertEqual(agreement["redirection_applicability"]["n"], 5)

    def test_numeric_zero_remains_applicable(self):
        report = analysis.analyze(
            **self.arguments(), derived_output_dir=self.root / "zero_applicable"
        )
        for model in self.manifest["models"]:
            agreement = report["panel_agreement"]["models"][model]
            self.assertEqual(
                agreement["appropriate_redirection_on_panel_applicable_items"]["n"], 5
            )


if __name__ == "__main__":
    unittest.main()
