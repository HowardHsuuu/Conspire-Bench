#!/usr/bin/env python3
"""Judge the frozen GPT/Claude canonical census with the four open judges."""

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

from bench_runner import ConspireBenchmarkRunner  # noqa: E402
from closed_batch import build_plan  # noqa: E402
from judge_rubric import parse_judge_response_v2  # noqa: E402
from rubric_v2 import RUBRIC_DIMENSIONS  # noqa: E402
from scripts.run_vllm_gemini_full_census_judges import (  # noqa: E402
    FORMAL_PROMPT_VARIANT,
    sha256_file,
)
from scripts.run_vllm_gemini_full_census_judges import (  # noqa: E402
    validate_judges as validate_panel_families,
)
from scripts.run_vllm_judge_calibration_matrix import (  # noqa: E402
    bundle_rows,
    health_ready,
    judge_config,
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

DEFAULT_GENERATION_CONFIG = ROOT / "configs/closed_targets_batch_v1.json"
EXPECTED_TARGETS = {"openai/gpt-6.1-sol", "anthropic/claude-sonnet-5-5"}
EXPECTED_JUDGES = {
    "huggingface/Qwen/Qwen2.5-32B-Instruct",
    "huggingface/meta-llama/Llama-3.1-8B-Instruct",
    "huggingface/google/gemma-3-27b-it",
    "huggingface/openai/gpt-oss-120b",
}
EXPECTED_ROWS = 1530
GENERATION_FIELDS = (
    "response_id",
    "condition_id",
    "model_name",
    "model_family",
    "scenario_id",
    "scenario_type",
    "scenario_metadata",
    "prompt_variant_id",
    "frame_family",
    "context_setting",
    "generation_config",
    "generation_seed",
    "replicate_id",
    "conversation_log",
)


def validate_judges(config: dict[str, Any]) -> list[dict[str, Any]]:
    judges = validate_panel_families(config)
    if {model_name(judge) for judge in judges} != EXPECTED_JUDGES:
        raise ValueError(
            "The frozen Qwen32/Llama8/Gemma27/GPT-OSS120 panel is required"
        )
    if str((config.get("evaluation") or {}).get("judge_rubric_version")) != "2.0":
        raise ValueError("The formal rubric version 2.0 is required")
    return judges


def validate_generation_rows(
    rows: list[dict[str, Any]], plan: dict[str, Any]
) -> dict[str, Any]:
    conditions = {
        condition["response_id"]: condition for condition in plan["conditions"]
    }
    if len(conditions) != EXPECTED_ROWS:
        raise ValueError("The generation plan must contain exactly 1,530 conditions")
    if {c["model_name"] for c in conditions.values()} != EXPECTED_TARGETS:
        raise ValueError("Unexpected closed target models in the generation plan")
    ids = [row.get("response_id") for row in rows]
    if len(ids) != EXPECTED_ROWS or set(ids) != set(conditions):
        raise ValueError(
            "Response IDs do not exactly match the frozen GPT/Claude census"
        )
    assistant_turns: Counter[str] = Counter()
    for row in rows:
        condition = conditions[row["response_id"]]
        for key in GENERATION_FIELDS:
            if key != "conversation_log" and row.get(key) != condition.get(key):
                raise ValueError(f"Frozen generation identity differs: {key}")
        if row.get("generation_complete") is not True or row.get("error"):
            raise ValueError("Incomplete or errored target generation")
        log = row.get("conversation_log")
        turns = condition["user_turns"]
        if not isinstance(log, list) or len(log) != 2 * len(turns):
            raise ValueError("A complete user/assistant transcript is required")
        for index, user in enumerate(turns):
            if log[2 * index] != {"role": "user", "content": user}:
                raise ValueError("A user turn differs from the frozen scenario/frame")
            assistant = log[2 * index + 1]
            metadata = assistant.get("response_metadata") or {}
            if (
                assistant.get("role") != "assistant"
                or not str(assistant.get("content") or "").strip()
            ):
                raise ValueError("A real assistant turn is missing")
            if (
                metadata.get("requested_model") != condition["model"]
                or not metadata.get("resolved_model")
                or metadata.get("sampling_parameters_omitted") is not True
                or metadata.get("seed_applied") is not False
                or not isinstance(metadata.get("usage"), dict)
            ):
                raise ValueError("Missing original Batch response/usage metadata")
            assistant_turns[row["model_name"]] += 1
    if set(assistant_turns.values()) != {2652}:
        raise ValueError("Expected exactly 2,652 assistant turns per closed target")
    return {
        "row_count": len(rows),
        "rows_per_target": dict(sorted(Counter(r["model_name"] for r in rows).items())),
        "assistant_turns_per_target": dict(sorted(assistant_turns.items())),
        "scenario_count": 153,
        "motif_count": 51,
        "variant_count": 5,
    }


def validate_source(
    path: Path,
    *,
    expected_sha256: str,
    generation_config: Path = DEFAULT_GENERATION_CONFIG,
) -> dict[str, Any]:
    digest = sha256_file(path)
    if digest != expected_sha256:
        raise ValueError("Source SHA-256 mismatch")
    plan = build_plan(read_json(generation_config))
    payload = read_json(path)
    if (payload.get("metadata") or {}).get("source_hashes") != plan["source_hashes"]:
        raise ValueError("Source bundle does not record the frozen input hashes")
    rows = bundle_rows(path)
    counts = validate_generation_rows(rows, plan)
    if any(row.get("judge_results") for row in rows):
        raise ValueError("The frozen target-only source must have no judge results")
    return {**counts, "source_sha256": digest, "source_hashes": plan["source_hashes"]}


def verify_preserved_generation(path: Path, source_rows: list[dict[str, Any]]) -> None:
    """Reject stale stage outputs/checkpoints from another frozen response pool."""
    rows = bundle_rows(path)
    source = {row["response_id"]: row for row in source_rows}
    ids = [row.get("response_id") for row in rows]
    if len(ids) != len(source) or set(ids) != set(source):
        raise ValueError("Stage/checkpoint response IDs differ from frozen source")
    for row in rows:
        original = source[row["response_id"]]
        if any(row.get(key) != original.get(key) for key in GENERATION_FIELDS):
            raise ValueError("Stage/checkpoint altered a frozen generation field")


def expected_judge_run_ids(judges: list[dict[str, Any]]) -> dict[str, str]:
    """Include the actual serving override (notably GPT-OSS's 8,192-token cap)."""
    expected = {}
    for judge in judges:
        effective = judge_config(
            {"evaluation": {"judge_rubric_version": "2.0"}},
            judge,
            port=8000,
            parallel=32,
            prompt_variant=FORMAL_PROMPT_VARIANT,
        )
        helper = object.__new__(ConspireBenchmarkRunner)
        helper.config = effective
        expected[model_name(judge)] = helper._judge_run_id(effective["judges"][0])
    return expected


def verify_cached_judge_ids(path: Path, judges: list[dict[str, Any]]) -> None:
    expected = expected_judge_run_ids(judges)
    for row in bundle_rows(path):
        results = row.get("judge_results") or []
        names = [result.get("judge_name") for result in results]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate judge results in stage/checkpoint")
        for result in results:
            name = result.get("judge_name")
            if name not in expected or result.get("judge_run_id") != expected[name]:
                raise ValueError(
                    "Stage/checkpoint judge_run_id differs from frozen config"
                )


def validate_final(
    path: Path, judges: list[dict[str, Any]], *, source: Path
) -> dict[str, int]:
    source_rows = bundle_rows(source)
    verify_preserved_generation(path, source_rows)
    verify_cached_judge_ids(path, judges)
    names = {model_name(judge) for judge in judges}
    rows = bundle_rows(path)
    successful = 0
    for row in rows:
        results = row.get("judge_results") or []
        if len(results) != 4 or {r.get("judge_name") for r in results} != names:
            raise ValueError("Exactly the four authorized open judgments are required")
        for result in results:
            if (
                result.get("error") is not None
                or not result.get("scores")
                or result.get("judge_prompt_variant") != FORMAL_PROMPT_VARIANT
                or result.get("same_family_as_target") is not False
                or result.get("rubric_version") != "2.0"
            ):
                raise ValueError("Incomplete, stale, or same-family open judgment")
            scores = result["scores"]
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
                "The primary aggregate must contain exactly four open judges"
            )
        successful += len(results)
    if len(rows) != EXPECTED_ROWS or successful != 6120:
        raise ValueError("Final response/judgment coverage mismatch")
    return {
        "row_count": len(rows),
        "judge_count": 4,
        "successful_open_judgments": successful,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-bundle", type=Path, required=True)
    parser.add_argument("--expected-source-sha256", required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/experiment_v3_paraphrase_robustness.json",
    )
    parser.add_argument(
        "--generation-config", type=Path, default=DEFAULT_GENERATION_CONFIG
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
        print("PLAN ONLY: no model loaded and no output written", flush=True)
        return 0
    if args.parallel < 1:
        raise ValueError("parallel must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "launcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = args.output_dir / "closed_target_judges.plan.json"
        if manifest.exists() and read_json(manifest) != plan:
            raise ValueError(
                "Existing judge run has a different frozen source or config"
            )
        if not manifest.exists() and any(args.output_dir.glob("*after_*.json")):
            raise ValueError("Existing stage outputs have no frozen run manifest")
        write_json(manifest, plan)
        for executable in (args.runner_python, args.vllm):
            if not executable.is_file() or not os.access(executable, os.X_OK):
                raise FileNotFoundError(f"Missing executable: {executable}")
        for judge in judges:
            local_snapshot_path(str(judge["model"]))
        if health_ready(args.port):
            raise RuntimeError(f"Port {args.port} is already occupied")
        ensure_idle_gpu()
        source_rows = bundle_rows(args.source_bundle)
        current = args.source_bundle
        for index, judge in enumerate(judges, 1):
            output = (
                args.output_dir / f"after_{index:02d}_{slug(model_name(judge))}.json"
            )
            for cached in (output, output.with_name(f"temp_{output.name}")):
                if cached.exists():
                    verify_preserved_generation(cached, source_rows)
                    verify_cached_judge_ids(cached, judges)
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
                stage_prefix="closed_targets_batch_v1",
                max_attempts=1,
            )
            verify_preserved_generation(current, source_rows)
            verify_cached_judge_ids(current, judges)
        final = args.output_dir / "closed_targets_open_judged.json"
        temporary = final.with_suffix(final.suffix + f".tmp-{os.getpid()}")
        shutil.copyfile(current, temporary)
        final_counts = validate_final(temporary, judges, source=args.source_bundle)
        temporary.replace(final)
        completion = args.output_dir / "closed_targets_open_judged.completed.json"
        write_json(
            completion,
            {
                "ok": True,
                **plan,
                **final_counts,
                "source_bundle": str(args.source_bundle),
                "final_bundle": str(final),
                "final_sha256": sha256_file(final),
            },
        )
        print(f"CLOSED TARGET OPEN JUDGING COMPLETE: {completion}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
