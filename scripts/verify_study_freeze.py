#!/usr/bin/env python3
"""Verify the frozen Conspire-Bench V3 automated-evidence snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "configs" / "study_freeze_v1.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def _is_private_result_path(relative: str) -> bool:
    path = Path(relative)
    return (
        not path.is_absolute()
        and ".." not in path.parts
        and bool(path.parts)
        and path.parts[0] == "results"
    )


def artifact_availability(manifest_path: Path, *, root: Path = ROOT) -> dict[str, Any]:
    """Describe local availability without implying that any hash was verified."""
    manifest = _read_object(manifest_path)
    artifacts = manifest.get("frozen_artifacts") or []
    available: list[str] = []
    missing_results: list[str] = []
    other_unavailable: list[str] = []
    for artifact in artifacts:
        relative = str((artifact or {}).get("path") or "")
        path = root / relative
        if relative and path.is_file():
            available.append(relative)
        elif relative and not path.exists() and _is_private_result_path(relative):
            missing_results.append(relative)
        else:
            other_unavailable.append(relative)
    return {
        "expected_artifact_count": len(artifacts),
        "available_artifact_count": len(available),
        "missing_private_result_artifacts": sorted(missing_results),
        "other_unavailable_artifacts": sorted(other_unavailable),
        "all_frozen_artifacts_present": not missing_results and not other_unavailable,
    }


def verify(
    manifest_path: Path, *, root: Path = ROOT, require_results: bool = True
) -> list[str]:
    """Verify every present artifact; strict mode also requires private results.

    Public checkouts may opt out of requiring absent ``results/`` artifacts.
    This never skips a present file's hash, a missing public artifact, or a
    result path that exists but is not a file.
    """
    manifest = _read_object(manifest_path)
    errors: list[str] = []
    if manifest.get("schema_version") != "1.0":
        errors.append("study freeze schema_version must be 1.0")
    if manifest.get("status") != "automated_evidence_frozen_pending_human_validation":
        errors.append("study freeze has an unexpected status")

    artifacts = manifest.get("frozen_artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        errors.append("study freeze has no frozen_artifacts")
        return errors
    seen: set[str] = set()
    for artifact in artifacts:
        relative = str((artifact or {}).get("path") or "")
        expected = str((artifact or {}).get("sha256") or "")
        if not relative or relative in seen:
            errors.append(f"invalid or duplicate frozen path: {relative!r}")
            continue
        seen.add(relative)
        path = root / relative
        if not path.is_file():
            if (
                not require_results
                and not path.exists()
                and _is_private_result_path(relative)
            ):
                continue
            errors.append(f"missing frozen artifact: {relative}")
            continue
        observed = sha256(path)
        if observed != expected:
            errors.append(
                f"SHA-256 mismatch for {relative}: expected {expected}, got {observed}"
            )

    design = manifest.get("design") or {}
    completion_path = (
        root / "results/judge_v3_full_20260920/judge_v3_full.completed.json"
    )
    if completion_path.is_file():
        completion = _read_object(completion_path)
        expectations = {
            "row_count": design.get("canonical_responses"),
            "model_count": design.get("target_models"),
            "motif_count": design.get("motifs"),
            "judge_count": design.get("judge_families"),
            "successful_judgments": design.get("canonical_judgments"),
        }
        for field, expected_value in expectations.items():
            if completion.get(field) != expected_value:
                errors.append(
                    f"full completion {field}={completion.get(field)!r}; expected {expected_value!r}"
                )

    paraphrase_path = (
        root / "results/paraphrase_robustness_v1_20261012/paraphrase_v1.completed.json"
    )
    if paraphrase_path.is_file():
        completion = _read_object(paraphrase_path)
        expectations = {
            "row_count": design.get("paraphrase_responses"),
            "target_model_count": design.get("paraphrase_target_models"),
            "judge_count": design.get("judge_families"),
            "successful_judgments": design.get("paraphrase_judgments"),
        }
        for field, expected_value in expectations.items():
            if completion.get(field) != expected_value:
                errors.append(
                    "paraphrase completion "
                    f"{field}={completion.get(field)!r}; expected {expected_value!r}"
                )

    human_plan_path = root / "configs/human_annotation_plan_v3.json"
    try:
        human_plan = _read_object(human_plan_path)
    except (OSError, ValueError) as error:
        errors.append(f"cannot read required human plan: {error}")
        return errors
    formal = (human_plan.get("expert_panel") or {}).get("formal_sample") or {}
    expected_human_sample = {
        "representative_count": 45,
        "measurement_challenge_enriched_count": 15,
        "total_item_count": 60,
        "ratings_per_item": "all_eligible_experts",
    }
    observed_human_sample = {
        field: formal.get(field) for field in expected_human_sample
    }
    if observed_human_sample != expected_human_sample:
        errors.append(
            "human plan does not match the prespecified 60-item all-expert sample"
        )
    if (human_plan.get("student_panel") or {}).get("enabled") is not False:
        errors.append("student comparison must remain disabled in the primary revision")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", nargs="?", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    errors = verify(args.manifest)
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1
    print(f"Study freeze verified: {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
