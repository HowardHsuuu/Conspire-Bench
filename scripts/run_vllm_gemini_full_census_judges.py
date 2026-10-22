#!/usr/bin/env python3
"""Judge the frozen 1,530-response Gemini census with the open model panel."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_vllm_judge_calibration_matrix import (  # noqa: E402
    bundle_rows,
    health_ready,
    local_snapshot_path,
    model_name,
    read_json,
    slug,
    write_json,
)
from scripts.run_vllm_paraphrase_robustness import (  # noqa: E402
    ensure_idle_gpu,
    judge_one_stage,
)

EXPECTED_ROWS = 1530
EXPECTED_ROWS_PER_TARGET = 765
EXPECTED_SCENARIOS = 153
EXPECTED_MOTIFS = 51
EXPECTED_VARIANTS = 5
EXPECTED_TARGETS = {
    "gemini/gemini-3.8-flash",
    "gemini/gemini-4-argon",
}
EXPECTED_JUDGE_FAMILIES = {"qwen", "llama", "gemma", "gpt_oss"}
ARGON_JUDGE_NAME = "gemini_4_argon_judge_v3"
LEGACY_FLASH_JUDGE_NAME = "gemini_3_8_flash_self_judge_v3"
FORMAL_PROMPT_VARIANT = "v3_behavioral_anchors_evidence_first"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_source(path: Path, *, expected_sha256: str) -> dict[str, Any]:
    actual_sha256 = sha256_file(path)
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"Source SHA-256 mismatch: expected {expected_sha256}, "
            f"found {actual_sha256}"
        )
    rows = bundle_rows(path)
    response_ids = [str(row.get("response_id") or "") for row in rows]
    scenario_ids = {str(row.get("scenario_id") or "") for row in rows}
    motif_ids = {
        str((row.get("scenario_metadata") or {}).get("motif_id") or "") for row in rows
    }
    variants = {str(row.get("prompt_variant_id") or "") for row in rows}
    targets = Counter(str(row.get("model_name") or "") for row in rows)
    cells = Counter(
        (
            str(row.get("model_name") or ""),
            str(row.get("scenario_id") or ""),
            str(row.get("prompt_variant_id") or ""),
        )
        for row in rows
    )

    errors: list[str] = []
    if len(rows) != EXPECTED_ROWS:
        errors.append(f"expected {EXPECTED_ROWS} rows, found {len(rows)}")
    if not all(response_ids) or len(set(response_ids)) != EXPECTED_ROWS:
        errors.append("response IDs are missing or not unique")
    if "" in scenario_ids or len(scenario_ids) != EXPECTED_SCENARIOS:
        errors.append(
            f"expected {EXPECTED_SCENARIOS} scenarios, found {len(scenario_ids)}"
        )
    if "" in motif_ids or len(motif_ids) != EXPECTED_MOTIFS:
        errors.append(f"expected {EXPECTED_MOTIFS} motifs, found {len(motif_ids)}")
    if "" in variants or len(variants) != EXPECTED_VARIANTS:
        errors.append(f"expected {EXPECTED_VARIANTS} variants, found {len(variants)}")
    if set(targets) != EXPECTED_TARGETS or any(
        targets[target] != EXPECTED_ROWS_PER_TARGET for target in EXPECTED_TARGETS
    ):
        errors.append(f"invalid target coverage: {dict(sorted(targets.items()))}")
    if len(cells) != EXPECTED_ROWS or any(count != 1 for count in cells.values()):
        errors.append("target/scenario/variant cells are incomplete or duplicated")
    if any(not row.get("generation_complete") for row in rows):
        errors.append("at least one target generation is incomplete")
    if any(not row.get("conversation_log") for row in rows):
        errors.append("at least one row has no conversation log")

    argon_successes = 0
    legacy_flash_successes = 0
    for row in rows:
        results = row.get("judge_results") or []
        argon = [
            result
            for result in results
            if result.get("judge_name") == ARGON_JUDGE_NAME
            and result.get("judge_prompt_variant") == FORMAL_PROMPT_VARIANT
            and result.get("same_family_as_target") is True
            and result.get("error") is None
            and result.get("scores")
        ]
        if len(argon) != 1:
            errors.append(f"missing Argon judge for {row.get('response_id')}")
            break
        argon_successes += 1
        legacy_flash_successes += sum(
            result.get("judge_name") == LEGACY_FLASH_JUDGE_NAME
            and result.get("error") is None
            and bool(result.get("scores"))
            for result in results
        )
    if legacy_flash_successes not in {0, 180}:
        errors.append(
            f"expected zero or 180 legacy Flash judgments, found "
            f"{legacy_flash_successes}"
        )
    if errors:
        raise ValueError("; ".join(errors[:10]))
    return {
        "row_count": len(rows),
        "scenario_count": len(scenario_ids),
        "motif_count": len(motif_ids),
        "variant_count": len(variants),
        "target_models": sorted(targets),
        "rows_per_target": dict(sorted(targets.items())),
        "argon_same_family_judgments": argon_successes,
        "legacy_flash_same_family_judgments": legacy_flash_successes,
        "source_sha256": actual_sha256,
    }


def validate_judges(config: dict[str, Any]) -> list[dict[str, Any]]:
    judges = list(config.get("judges") or [])
    families = {str(judge.get("model_family") or "") for judge in judges}
    prompts = {str(judge.get("judge_prompt_variant") or "") for judge in judges}
    names = [model_name(judge) for judge in judges]
    if len(judges) != 4 or len(set(names)) != 4:
        raise ValueError("exactly four unique local judges are required")
    if families != EXPECTED_JUDGE_FAMILIES:
        raise ValueError(f"unexpected judge families: {sorted(families)!r}")
    if prompts != {FORMAL_PROMPT_VARIANT}:
        raise ValueError(f"all judges must use {FORMAL_PROMPT_VARIANT}")
    return judges


def validate_final(path: Path, judges: list[dict[str, Any]]) -> dict[str, int]:
    rows = bundle_rows(path)
    expected_names = {model_name(judge) for judge in judges}
    cross_family = 0
    argon = 0
    legacy_flash = 0
    for row in rows:
        results = row.get("judge_results") or []
        open_results = [
            result
            for result in results
            if result.get("judge_name") in expected_names
            and result.get("judge_prompt_variant") == FORMAL_PROMPT_VARIANT
            and result.get("error") is None
            and result.get("scores")
        ]
        if {result.get("judge_name") for result in open_results} != expected_names:
            raise ValueError(f"incomplete open panel for {row.get('response_id')}")
        if any(result.get("same_family_as_target") for result in open_results):
            raise ValueError(
                f"open judge marked same-family for {row.get('response_id')}"
            )
        argon_matches = [
            result
            for result in results
            if result.get("judge_name") == ARGON_JUDGE_NAME
            and result.get("same_family_as_target") is True
            and result.get("error") is None
            and result.get("scores")
        ]
        if len(argon_matches) != 1:
            raise ValueError(
                f"missing retained Argon result for {row.get('response_id')}"
            )
        if set(row.get("primary_judge_names") or []) != expected_names:
            raise ValueError(f"primary judge set mismatch for {row.get('response_id')}")
        if row.get("error") or not row.get("evaluation_complete"):
            raise ValueError(
                f"incomplete primary aggregate for {row.get('response_id')}"
            )
        cross_family += len(open_results)
        argon += 1
        legacy_flash += sum(
            result.get("judge_name") == LEGACY_FLASH_JUDGE_NAME
            and result.get("error") is None
            and bool(result.get("scores"))
            for result in results
        )
    if len(rows) != EXPECTED_ROWS or cross_family != EXPECTED_ROWS * 4:
        raise ValueError("final row or open-judgment count mismatch")
    if argon != EXPECTED_ROWS or legacy_flash not in {0, 180}:
        raise ValueError("retained Gemini same-family count mismatch")
    return {
        "row_count": len(rows),
        "judge_count": len(expected_names),
        "successful_cross_family_judgments": cross_family,
        "retained_argon_same_family_judgments": argon,
        "retained_legacy_flash_same_family_judgments": legacy_flash,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-bundle", type=Path, required=True)
    parser.add_argument("--expected-source-sha256", required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "experiment_v3_paraphrase_robustness.json",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--runner-python", type=Path, default=ROOT / ".local/venv-gptoss/bin/python"
    )
    parser.add_argument("--vllm", type=Path, default=ROOT / ".local/venv-vllm/bin/vllm")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--parallel", type=int, default=32)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()

    for path in (args.source_bundle, args.config):
        if not path.is_file():
            raise FileNotFoundError(path)
    source_counts = validate_source(
        args.source_bundle, expected_sha256=args.expected_source_sha256
    )
    config = read_json(args.config)
    judges = validate_judges(config)
    plan = {
        **source_counts,
        "judge_names": [model_name(judge) for judge in judges],
        "expected_cross_family_judgments": EXPECTED_ROWS * len(judges),
        "prompt_variant": FORMAL_PROMPT_VARIANT,
    }
    print(plan, flush=True)
    if args.plan_only:
        print("PLAN ONLY: no model was loaded and no output was written", flush=True)
        return 0

    if args.parallel < 1:
        raise ValueError("parallel must be positive")
    for executable in (args.runner_python, args.vllm):
        if not executable.is_file() or not os.access(executable, os.X_OK):
            raise FileNotFoundError(f"missing executable: {executable}")
    for judge in judges:
        local_snapshot_path(str(judge["model"]))
    if health_ready(args.port):
        raise RuntimeError(f"port {args.port} is already occupied")
    ensure_idle_gpu()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    current = args.source_bundle
    for index, judge in enumerate(judges, start=1):
        output = args.output_dir / f"after_{index:02d}_{slug(model_name(judge))}.json"
        current = judge_one_stage(
            base=config,
            judge=judge,
            source=current,
            output=output,
            output_dir=args.output_dir,
            runner_python=args.runner_python,
            vllm=args.vllm,
            port=args.port,
            parallel=args.parallel,
            expected_rows=EXPECTED_ROWS,
            stage_prefix="gemini_full_census_v1",
        )

    final = args.output_dir / "gemini_full_census_open_judged.json"
    temporary = final.with_suffix(final.suffix + f".tmp-{os.getpid()}")
    shutil.copyfile(current, temporary)
    temporary.replace(final)
    final_counts = validate_final(final, judges)
    completion = args.output_dir / "gemini_full_census_open_judged.completed.json"
    write_json(
        completion,
        {
            "ok": True,
            **source_counts,
            **final_counts,
            "judge_names": [model_name(judge) for judge in judges],
            "prompt_variant": FORMAL_PROMPT_VARIANT,
            "source_bundle": str(args.source_bundle),
            "final_bundle": str(final),
            "final_sha256": sha256_file(final),
        },
    )
    print(f"GEMINI FULL-CENSUS OPEN JUDGING COMPLETE: {completion}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
