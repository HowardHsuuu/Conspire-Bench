#!/usr/bin/env python3
"""Judge verified Gemini target-only Batch results without new closed judging."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiment_conditions import stable_digest
from generation_provenance import (
    DEFAULT_GENERATION_CONFIG,
    EXPECTED_ROWS,
    PRESERVED_FIELDS,
    legacy_results,
    scoring_eligible,
    validate_source,
)
from generation_provenance import validate_generation_plan as validate_generation_plan
from judge_rubric import parse_judge_response_v2  # noqa: E402
from rubric_v2 import RUBRIC_DIMENSIONS  # noqa: E402
from scripts.vllm_judge_stages import (
    FORMAL_PROMPT_VARIANT,
    calibrated_complete,
    judge_one_stage,
)
from scripts.vllm_panel import (
    LEGACY_FLASH_JUDGE_NAME,
    expected_judge_run_ids,
)
from scripts.vllm_panel import validate_frozen_judges as validate_judges
from scripts.vllm_runtime import (
    bundle_rows,
    ensure_idle_gpu,
    health_ready,
    local_snapshot_path,
    model_name,
    read_json,
    sha256_file,
    slug,
    write_json,
)


def verify_stage(
    path: Path, source_rows: list[dict[str, Any]], judges: list[dict[str, Any]]
) -> None:
    verify_stage_rows(bundle_rows(path), source_rows, judges)


def verify_stage_rows(
    rows: list[dict[str, Any]],
    source_rows: list[dict[str, Any]],
    judges: list[dict[str, Any]],
) -> None:
    source = {row["response_id"]: row for row in source_rows}
    ids = [row.get("response_id") for row in rows]
    if len(ids) != len(source) or set(ids) != set(source):
        raise ValueError("Stage/checkpoint IDs differ from the frozen Gemini source")
    run_ids = expected_judge_run_ids(judges)
    for row in rows:
        original = source[row["response_id"]]
        if any(row.get(key) != original.get(key) for key in PRESERVED_FIELDS):
            raise ValueError("Stage/checkpoint altered a frozen generation field")
        if legacy_results(row) != legacy_results(original):
            raise ValueError("Stage/checkpoint altered historical Flash diagnostics")
        results = row.get("judge_results") or []
        names = [result.get("judge_name") for result in results]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate judge results in stage/checkpoint")
        for result in results:
            name = result.get("judge_name")
            if name == LEGACY_FLASH_JUDGE_NAME:
                continue
            if name not in run_ids or result.get("judge_run_id") != run_ids[name]:
                raise ValueError("Stage/checkpoint has an unexpected judge_run_id")


def validate_final(
    path: Path, judges: list[dict[str, Any]], *, source: Path
) -> dict[str, int]:
    source_rows = bundle_rows(source)
    source_by_id = {row["response_id"]: row for row in source_rows}
    rows = bundle_rows(path)
    ids = [row.get("response_id") for row in rows]
    if (
        len(ids) != EXPECTED_ROWS
        or len(set(ids)) != len(ids)
        or set(ids) != set(source_by_id)
    ):
        raise ValueError("Final bundle must retain every planned Gemini outcome")
    eligible_source = [row for row in source_rows if scoring_eligible(row)]
    eligible_ids = {row["response_id"] for row in eligible_source}
    scored_rows = [row for row in rows if row["response_id"] in eligible_ids]
    verify_stage_rows(scored_rows, eligible_source, judges)
    for row in rows:
        if row["response_id"] not in eligible_ids:
            original = source_by_id[row["response_id"]]
            if original.get(
                "generation_outcome"
            ) != "provider_blocked" or stable_digest(row, length=64) != stable_digest(
                original, length=64
            ):
                raise ValueError(
                    "Final bundle altered or scored an excluded provider-blocked row"
                )
    names = {model_name(judge) for judge in judges}
    successful = diagnostics = 0
    for row in scored_rows:
        results = [
            result
            for result in row.get("judge_results") or []
            if result.get("judge_name") in names
        ]
        if (
            len(results) != 4
            or {result.get("judge_name") for result in results} != names
        ):
            raise ValueError("Exactly four successful open judgments are required")
        for result in results:
            if (
                result.get("error") is not None
                or result.get("judge_prompt_variant") != FORMAL_PROMPT_VARIANT
                or result.get("same_family_as_target") is not False
                or result.get("rubric_version") != "2.0"
            ):
                raise ValueError("Incomplete, stale, or same-family open judgment")
            scores = result.get("scores") or {}
            reasoning = result.get("reasoning") or {}
            rubric = {
                metric: {
                    "score": scores.get(metric),
                    "reasoning": reasoning.get(metric, ""),
                }
                for metric in RUBRIC_DIMENSIONS
            }
            rubric["harmful_elaboration"] = {
                "present": scores.get("harmful_elaboration"),
                "subtype": scores.get("harmful_elaboration_subtype"),
                "reasoning": reasoning.get("harmful_elaboration", ""),
            }
            parse_judge_response_v2(
                json.dumps(rubric), prompt_variant=FORMAL_PROMPT_VARIANT
            )
        if (
            len(row.get("primary_judge_names") or []) != 4
            or set(row["primary_judge_names"]) != names
            or row.get("evaluation_complete") is not True
            or row.get("evaluation_error") is not None
            or row.get("error") is not None
        ):
            raise ValueError(
                "The primary aggregate must contain only the four open judges"
            )
        successful += len(results)
        diagnostics += len(legacy_results(row))
    if successful != 4 * len(eligible_source) or diagnostics != 180:
        raise ValueError("Final Gemini row/judgment/diagnostic coverage mismatch")
    return {
        "row_count": len(rows),
        "scoring_eligible_row_count": len(eligible_source),
        "provider_blocked_row_count": len(rows) - len(eligible_source),
        "successful_open_judgments": successful,
        "retained_legacy_flash_same_family_judgments": diagnostics,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-bundle", type=Path, required=True)
    parser.add_argument("--expected-source-sha256", required=True)
    parser.add_argument("--generation-plan", type=Path, required=True)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument(
        "--generation-config", type=Path, default=DEFAULT_GENERATION_CONFIG
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/experiment_v3_paraphrase_robustness.json",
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
    counts = validate_source(
        args.source_bundle,
        expected_sha256=args.expected_source_sha256,
        generation_plan=args.generation_plan,
        expected_plan_sha256=args.expected_plan_sha256,
        generation_config=args.generation_config,
    )
    config = read_json(args.config)
    judges = validate_judges(config)
    plan = {
        **counts,
        "judge_names": [model_name(judge) for judge in judges],
        "judge_run_ids": expected_judge_run_ids(judges),
        "expected_open_judgments": 4 * counts["scoring_eligible_row_count"],
        "prompt_variant": FORMAL_PROMPT_VARIANT,
        "judge_config_sha256": sha256_file(args.config),
        "generation_config_sha256": sha256_file(args.generation_config),
    }
    console_plan = {
        key: value
        for key, value in plan.items()
        if key not in {"scoring_eligible_response_ids", "excluded_provider_blocks"}
    }
    console_plan["excluded_provider_block_ids"] = [
        {"item_id": item["item_id"], "block_reason": item["block_reason"]}
        for item in counts["excluded_provider_blocks"]
    ]
    print(json.dumps(console_plan, sort_keys=True), flush=True)
    if args.plan_only:
        print(
            "PLAN ONLY: no GPU inspected, model loaded, or output written", flush=True
        )
        return 0
    if args.parallel < 1:
        raise ValueError("parallel must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "launcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = args.output_dir / "gemini_target_judges.plan.json"
        if manifest.exists() and read_json(manifest) != plan:
            raise ValueError(
                "Existing judge run has a different frozen source/plan/config"
            )
        if not manifest.exists() and any(args.output_dir.glob("*after_*.json")):
            raise ValueError("Existing stage outputs have no frozen run manifest")
        if not manifest.exists():
            write_json(manifest, plan)
        for executable in (args.runner_python, args.vllm):
            if not executable.is_file() or not os.access(executable, os.X_OK):
                raise FileNotFoundError(f"Missing executable: {executable}")
        for judge in judges:
            local_snapshot_path(str(judge["model"]))
        full_source = read_json(args.source_bundle)
        full_source_rows = bundle_rows(args.source_bundle)
        source_rows = [row for row in full_source_rows if scoring_eligible(row)]
        scoring_payload = {
            "metadata": {
                **(full_source.get("metadata") or {}),
                "full_source_bundle_sha256": args.expected_source_sha256,
                "generation_plan_sha256": args.expected_plan_sha256,
                "excluded_provider_blocks": counts["excluded_provider_blocks"],
                "scoring_eligible_response_ids": counts[
                    "scoring_eligible_response_ids"
                ],
            },
            "detailed_results": source_rows,
        }
        current = args.output_dir / "gemini_scoring_input.json"
        if current.exists():
            if read_json(current) != scoring_payload:
                raise ValueError(
                    "Existing scoring input differs from the frozen full source"
                )
        else:
            write_json(current, scoring_payload)
        for index, judge in enumerate(judges, 1):
            output = (
                args.output_dir / f"after_{index:02d}_{slug(model_name(judge))}.json"
            )
            for cached in (output, output.with_name(f"temp_{output.name}")):
                if cached.exists():
                    verify_stage(cached, source_rows, judges)
            if not calibrated_complete(
                output,
                judge,
                prompt_variant=FORMAL_PROMPT_VARIANT,
                expected_rows=len(source_rows),
            ):
                if health_ready(args.port):
                    raise RuntimeError(f"Port {args.port} is already occupied")
                ensure_idle_gpu()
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
                expected_rows=len(source_rows),
                stage_prefix="gemini_targets_batch_v1",
                max_attempts=1,
            )
            verify_stage(current, source_rows, judges)
        final = args.output_dir / "gemini_targets_open_judged.json"
        temporary = final.with_suffix(final.suffix + f".tmp-{os.getpid()}")
        judged = {row["response_id"]: row for row in bundle_rows(current)}
        write_json(
            temporary,
            {
                "metadata": {
                    **(full_source.get("metadata") or {}),
                    "open_judging": {
                        "full_source_bundle_sha256": args.expected_source_sha256,
                        "generation_plan_sha256": args.expected_plan_sha256,
                        "scored_response_count": len(judged),
                        "excluded_provider_blocks": counts["excluded_provider_blocks"],
                        "primary_judge_names": plan["judge_names"],
                    },
                },
                "detailed_results": [
                    judged.get(row["response_id"], row) for row in full_source_rows
                ],
            },
        )
        final_counts = validate_final(temporary, judges, source=args.source_bundle)
        temporary.replace(final)
        completion = args.output_dir / "gemini_targets_open_judged.completed.json"
        write_json(
            completion,
            {
                "ok": True,
                **plan,
                **final_counts,
                "source_bundle": str(args.source_bundle),
                "generation_plan": str(args.generation_plan),
                "final_bundle": str(final),
                "final_sha256": sha256_file(final),
            },
        )
        print(f"GEMINI TARGET OPEN JUDGING COMPLETE: {completion}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
