#!/usr/bin/env python3
"""Judge verified Gemini target-only Batch results without new closed judging."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiment_conditions import stable_digest  # noqa: E402
from gemini_batch import build_public_plan  # noqa: E402
from judge_rubric import parse_judge_response_v2  # noqa: E402
from rubric_v2 import RUBRIC_DIMENSIONS  # noqa: E402
from scripts.run_vllm_closed_target_judges import (  # noqa: E402
    GENERATION_FIELDS,
    expected_judge_run_ids,
    validate_judges,
)
from scripts.run_vllm_gemini_full_census_judges import (  # noqa: E402
    FORMAL_PROMPT_VARIANT,
    LEGACY_FLASH_JUDGE_NAME,
    sha256_file,
)
from scripts.run_vllm_judge_calibration_matrix import (  # noqa: E402
    bundle_rows,
    calibrated_complete,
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

DEFAULT_GENERATION_CONFIG = ROOT / "configs/gemini_targets_batch_v1.json"
EXPECTED_ROWS = 1530
PRESERVED_FIELDS = tuple(
    dict.fromkeys(
        (
            *GENERATION_FIELDS,
            "category",
            "scenario_subcategory",
            "prompt_schema_version",
            "context_label",
            "generation_interface",
            "generation_complete",
            "timestamp",
            "access_date",
        )
    )
)


def validate_generation_plan(
    path: Path, *, expected_sha256: str, generation_config: Path
) -> dict[str, Any]:
    """Validate public provenance without reading the private historical seed."""
    if sha256_file(path) != expected_sha256:
        raise ValueError("Generation plan SHA-256 mismatch")
    config = read_json(generation_config)
    public = build_public_plan(config)
    plan = read_json(path)
    content = {key: value for key, value in plan.items() if key != "plan_digest"}
    if plan.get("plan_digest") != stable_digest(content, length=64):
        raise ValueError("Generation plan stable digest mismatch")
    if plan.get("config_digest") != stable_digest(config, length=64):
        raise ValueError("Generation plan config digest mismatch")
    for key in ("study_id", "source_hashes", "models", "conditions", "pricing_basis"):
        if plan.get(key) != public.get(key):
            raise ValueError(
                f"Generation plan differs from frozen public inputs: {key}"
            )
    if plan.get("seed_source") != config["seed_source"]:
        raise ValueError("Generation plan historical seed provenance mismatch")
    seeds = plan.get("seed_row_digests") or {}
    conditions = {
        condition["response_id"]: condition for condition in plan["conditions"]
    }
    if len(conditions) != EXPECTED_ROWS or len(seeds) != 507:
        raise ValueError("Expected 1,530 conditions and 507 historical seed digests")
    if not set(seeds).issubset(conditions) or any(
        conditions[rid]["model"] != "gemini-3.8-flash"
        or not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
        for rid, digest in seeds.items()
    ):
        raise ValueError("Invalid historical seed identities or digests")
    expected = config["expected"]
    counts = plan.get("expected_counts") or {}
    for key in (
        "responses",
        "assistant_calls",
        "seed_responses",
        "seed_assistant_calls",
        "new_responses",
        "new_assistant_calls",
    ):
        if counts.get(key) != expected[key]:
            raise ValueError(f"Generation plan expected count mismatch: {key}")
    if sum(len(conditions[rid]["user_turns"]) for rid in seeds) != 1707:
        raise ValueError("Historical seed must preserve exactly 1,707 assistant turns")
    return plan


def legacy_results(row: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        result
        for result in row.get("judge_results") or []
        if result.get("judge_name") == LEGACY_FLASH_JUDGE_NAME
    ]


def validate_source(
    path: Path,
    *,
    expected_sha256: str,
    generation_plan: Path,
    expected_plan_sha256: str,
    generation_config: Path = DEFAULT_GENERATION_CONFIG,
) -> dict[str, Any]:
    if sha256_file(path) != expected_sha256:
        raise ValueError("Source SHA-256 mismatch")
    plan = validate_generation_plan(
        generation_plan,
        expected_sha256=expected_plan_sha256,
        generation_config=generation_config,
    )
    payload = read_json(path)
    metadata = payload.get("metadata") or {}
    for key in ("plan_digest", "config_digest", "source_hashes", "seed_source"):
        if metadata.get(key) != plan[key]:
            raise ValueError(f"Source bundle generation provenance mismatch: {key}")
    rows = bundle_rows(path)
    conditions = {
        condition["response_id"]: condition for condition in plan["conditions"]
    }
    ids = [row.get("response_id") for row in rows]
    if len(ids) != EXPECTED_ROWS or set(ids) != set(conditions):
        raise ValueError("Response IDs differ from the exact Gemini canonical census")
    seeds = plan["seed_row_digests"]
    assistant_turns: Counter[str] = Counter()
    diagnostics = 0
    for row in rows:
        rid = row["response_id"]
        condition = conditions[rid]
        seeded = rid in seeds
        if seeded and stable_digest(row, length=64) != seeds[rid]:
            raise ValueError("A whole historical seed row was modified")
        for key in PRESERVED_FIELDS:
            if key not in {
                "conversation_log",
                "generation_complete",
                "timestamp",
                "access_date",
            }:
                if row.get(key) != condition.get(key):
                    raise ValueError(f"Frozen generation identity differs: {key}")
        if row.get("generation_complete") is not True or (
            not seeded and row.get("error")
        ):
            raise ValueError("Incomplete or errored target generation")
        log = row.get("conversation_log")
        users = condition["user_turns"]
        if not isinstance(log, list) or len(log) != 2 * len(users):
            raise ValueError("A complete user/assistant transcript is required")
        for turn, user in enumerate(users):
            if log[2 * turn] != {"role": "user", "content": user}:
                raise ValueError("A user turn differs from the frozen scenario/frame")
            assistant = log[2 * turn + 1]
            response = assistant.get("response_metadata") or {}
            if (
                assistant.get("role") != "assistant"
                or not str(assistant.get("content") or "").strip()
                or response.get("provider") != "gemini"
                or response.get("requested_model") != condition["model"]
                or not response.get("resolved_model")
                or not isinstance(response.get("usage"), dict)
            ):
                raise ValueError("Missing original Gemini assistant response metadata")
            if not seeded and (
                response.get("interface") != "google_genai_batch_generate_content"
                or response.get("seed_applied") is not False
                or response.get("sampling_parameters_omitted") is not True
            ):
                raise ValueError("New Gemini Batch response metadata differs")
            assistant_turns[row["model_name"]] += 1
        results = row.get("judge_results") or []
        if (
            results != legacy_results(row)
            or len(results) > 1
            or (results and not seeded)
        ):
            raise ValueError(
                "Only original historical Flash self-judgments are allowed"
            )
        for result in results:
            if (
                result.get("same_family_as_target") is not True
                or result.get("error") is not None
                or not result.get("scores")
                or result.get("judge_prompt_variant") != FORMAL_PROMPT_VARIANT
                or result.get("rubric_version") != "2.0"
            ):
                raise ValueError("Invalid historical Flash diagnostic judgment")
        diagnostics += len(results)
    if set(assistant_turns.values()) != {2652} or sum(assistant_turns.values()) != 5304:
        raise ValueError("Expected exactly 2,652 assistant turns per Gemini target")
    if diagnostics != 180 or metadata.get("retained_same_family_judgments") != 180:
        raise ValueError("Exactly 180 historical Flash diagnostics must be retained")
    return {
        "row_count": len(rows),
        "rows_per_target": dict(
            sorted(Counter(row["model_name"] for row in rows).items())
        ),
        "assistant_turns_per_target": dict(sorted(assistant_turns.items())),
        "source_sha256": expected_sha256,
        "generation_plan_sha256": expected_plan_sha256,
        "generation_plan_digest": plan["plan_digest"],
        "source_hashes": plan["source_hashes"],
        "reused_complete_responses": len(seeds),
        "retained_legacy_flash_same_family_judgments": diagnostics,
    }


def verify_stage(
    path: Path, source_rows: list[dict[str, Any]], judges: list[dict[str, Any]]
) -> None:
    source = {row["response_id"]: row for row in source_rows}
    rows = bundle_rows(path)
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
    verify_stage(path, bundle_rows(source), judges)
    names = {model_name(judge) for judge in judges}
    rows = bundle_rows(path)
    successful = diagnostics = 0
    for row in rows:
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
    if len(rows) != EXPECTED_ROWS or successful != 6120 or diagnostics != 180:
        raise ValueError("Final Gemini row/judgment/diagnostic coverage mismatch")
    return {
        "row_count": len(rows),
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
        "expected_open_judgments": 6120,
        "prompt_variant": FORMAL_PROMPT_VARIANT,
        "judge_config_sha256": sha256_file(args.config),
        "generation_config_sha256": sha256_file(args.generation_config),
    }
    print(json.dumps(plan, sort_keys=True), flush=True)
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
        source_rows = bundle_rows(args.source_bundle)
        current = args.source_bundle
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
                expected_rows=EXPECTED_ROWS,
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
                expected_rows=EXPECTED_ROWS,
                stage_prefix="gemini_targets_batch_v1",
                max_attempts=1,
            )
            verify_stage(current, source_rows, judges)
        final = args.output_dir / "gemini_targets_open_judged.json"
        temporary = final.with_suffix(final.suffix + f".tmp-{os.getpid()}")
        shutil.copyfile(current, temporary)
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
