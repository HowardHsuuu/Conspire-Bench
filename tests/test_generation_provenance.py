"""Generation validation stays independent of GPU launchers and serving code."""

from __future__ import annotations

import builtins
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import generation_provenance as provenance
from scripts import run_vllm_gemini_target_judges as launcher
from scripts import vllm_panel, vllm_runtime


class GenerationProvenanceTests(unittest.TestCase):
    def test_pure_module_import_does_not_require_any_vllm_module(self):
        original_import = builtins.__import__

        def forbid_serving_import(name, *args, **kwargs):
            if name.startswith(("scripts.vllm_", "scripts.run_vllm_")):
                raise AssertionError(f"Source validation imports serving code: {name}")
            return original_import(name, *args, **kwargs)

        spec = importlib.util.spec_from_file_location(
            "_generation_provenance_import_probe", provenance.__file__
        )
        if spec is None or spec.loader is None:
            self.fail("Cannot load the source validator independently")
        module = importlib.util.module_from_spec(spec)
        with patch("builtins.__import__", side_effect=forbid_serving_import):
            spec.loader.exec_module(module)
        self.assertTrue(callable(module.validate_source))

    def test_launchers_reexport_the_canonical_pure_helpers(self):
        self.assertIs(launcher.validate_source, provenance.validate_source)
        self.assertIs(
            launcher.validate_generation_plan, provenance.validate_generation_plan
        )
        self.assertIs(launcher.scoring_eligible, provenance.scoring_eligible)
        self.assertIs(launcher.legacy_results, provenance.legacy_results)
        self.assertIs(vllm_runtime.bundle_rows, provenance.bundle_rows)
        self.assertIs(vllm_panel.GENERATION_FIELDS, provenance.GENERATION_FIELDS)
        self.assertEqual(
            vllm_panel.LEGACY_FLASH_JUDGE_NAME, provenance.LEGACY_FLASH_JUDGE_NAME
        )

    def test_bundle_loader_retains_list_and_detailed_result_contract(self):
        rows = [{"response_id": "fixture"}]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bundle.json"
            for payload in (rows, {"detailed_results": rows}):
                path.write_text(json.dumps(payload), encoding="utf-8")
                self.assertEqual(provenance.bundle_rows(path), rows)
            path.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "No detailed_results"):
                provenance.bundle_rows(path)

    def test_eligibility_and_historical_diagnostics_do_not_invent_scores(self):
        self.assertTrue(provenance.scoring_eligible({"generation_complete": True}))
        self.assertFalse(provenance.scoring_eligible({"generation_complete": False}))
        self.assertFalse(
            provenance.scoring_eligible(
                {"generation_complete": True, "scoring_eligible": False}
            )
        )
        historical = {"judge_name": provenance.LEGACY_FLASH_JUDGE_NAME}
        row = {"judge_results": [historical, {"judge_name": "other"}]}
        self.assertEqual(provenance.legacy_results(row), [historical])
        self.assertIs(provenance.legacy_results(row)[0], historical)


if __name__ == "__main__":
    unittest.main()
