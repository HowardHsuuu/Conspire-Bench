from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import audit_release_readiness
from scripts.verify_study_freeze import artifact_availability, verify


class StudyFreezePublicCheckoutTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "configs").mkdir()
        self.public_path = self.root / "configs/public.json"
        self.public_path.write_text('{"public": true}\n', encoding="utf-8")
        self.result_payloads = {
            "results/run/first.json": b'{"result": 1}\n',
            "results/run/second.json": b'{"result": 2}\n',
        }
        artifacts = [
            {
                "path": "configs/public.json",
                "sha256": hashlib.sha256(self.public_path.read_bytes()).hexdigest(),
            },
            *[
                {"path": path, "sha256": hashlib.sha256(payload).hexdigest()}
                for path, payload in self.result_payloads.items()
            ],
        ]
        self.manifest_path = self.root / "configs/freeze.json"
        self.manifest_path.write_text(
            json.dumps(
                {
                    "schema_version": "1.0",
                    "status": "automated_evidence_frozen_pending_human_validation",
                    "frozen_artifacts": artifacts,
                }
            ),
            encoding="utf-8",
        )
        human_plan = {
            "expert_panel": {
                "formal_sample": {
                    "representative_count": 45,
                    "measurement_challenge_enriched_count": 15,
                    "total_item_count": 60,
                    "ratings_per_item": "all_eligible_experts",
                }
            },
            "student_panel": {"enabled": False},
        }
        (self.root / "configs/human_annotation_plan_v3.json").write_text(
            json.dumps(human_plan), encoding="utf-8"
        )

    def write_result(self, relative: str) -> Path:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.result_payloads[relative])
        return path

    def test_clean_public_checkout_verifies_available_artifacts_without_claiming_complete_evidence(
        self,
    ) -> None:
        self.assertEqual(
            verify(self.manifest_path, root=self.root, require_results=False), []
        )
        errors, report = audit_release_readiness._frozen_evidence_verification(
            self.manifest_path, root=self.root
        )
        self.assertEqual(errors, [])
        self.assertFalse(report["complete"])
        self.assertEqual(report["mode"], "public_checkout")
        self.assertEqual(
            report["status"],
            "available_artifacts_verified_private_results_unavailable",
        )
        self.assertEqual(report["available_artifact_count"], 1)
        self.assertEqual(
            report["missing_private_result_artifacts"],
            sorted(self.result_payloads),
        )

    def test_partial_private_snapshot_checks_present_result_and_reports_missing_one(
        self,
    ) -> None:
        self.write_result("results/run/first.json")
        self.assertEqual(
            verify(self.manifest_path, root=self.root, require_results=False), []
        )
        availability = artifact_availability(self.manifest_path, root=self.root)
        self.assertEqual(availability["available_artifact_count"], 2)
        self.assertEqual(
            availability["missing_private_result_artifacts"],
            ["results/run/second.json"],
        )
        self.assertFalse(availability["all_frozen_artifacts_present"])

    def test_standalone_verification_is_strict_by_default(self) -> None:
        errors = verify(self.manifest_path, root=self.root)
        self.assertEqual(
            errors,
            [f"missing frozen artifact: {path}" for path in self.result_payloads],
        )
        strict_errors, report = audit_release_readiness._frozen_evidence_verification(
            self.manifest_path, root=self.root, require_results=True
        )
        self.assertEqual(strict_errors, errors)
        self.assertEqual(report["status"], "verification_failed")
        self.assertFalse(report["complete"])
        self.assertEqual(report["mode"], "complete_snapshot")

    def test_present_private_hash_mismatch_always_fails(self) -> None:
        path = self.write_result("results/run/first.json")
        path.write_text('{"tampered": true}', encoding="utf-8")
        for require_results in (False, True):
            with self.subTest(require_results=require_results):
                errors = verify(
                    self.manifest_path,
                    root=self.root,
                    require_results=require_results,
                )
                self.assertTrue(
                    any(
                        error.startswith("SHA-256 mismatch for results/run/first.json")
                        for error in errors
                    )
                )

    def test_missing_public_artifact_always_fails(self) -> None:
        self.public_path.unlink()
        errors = verify(self.manifest_path, root=self.root, require_results=False)
        self.assertIn("missing frozen artifact: configs/public.json", errors)
        availability = artifact_availability(self.manifest_path, root=self.root)
        self.assertEqual(
            availability["other_unavailable_artifacts"], ["configs/public.json"]
        )

    def test_directory_in_place_of_private_artifact_is_not_waived(self) -> None:
        (self.root / "results/run/first.json").mkdir(parents=True)
        errors = verify(self.manifest_path, root=self.root, require_results=False)
        self.assertIn("missing frozen artifact: results/run/first.json", errors)

    def test_complete_snapshot_is_distinguished_from_public_partial_mode(self) -> None:
        for relative in self.result_payloads:
            self.write_result(relative)
        self.assertEqual(verify(self.manifest_path, root=self.root), [])
        errors, report = audit_release_readiness._frozen_evidence_verification(
            self.manifest_path, root=self.root
        )
        self.assertEqual(errors, [])
        self.assertTrue(report["complete"])
        self.assertEqual(report["status"], "full_frozen_snapshot_verified")
        self.assertEqual(report["missing_private_result_artifacts"], [])

    def test_audit_cli_propagates_explicit_strict_flag(self) -> None:
        with (
            patch(
                "sys.argv", ["audit_release_readiness.py", "--require-frozen-results"]
            ),
            patch.object(
                audit_release_readiness,
                "build_report",
                return_value={"code_ready": True},
            ) as build_report,
            patch("builtins.print"),
        ):
            self.assertEqual(audit_release_readiness.main(), 0)
        build_report.assert_called_once_with(require_frozen_results=True)


if __name__ == "__main__":
    unittest.main()
