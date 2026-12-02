"""Pure frozen-generation provenance and terminal-outcome source validation.

This module validates saved Gemini conversations and their public plans. It
never starts a model, inspects a GPU, contacts a provider, or writes a result.
It is shared by downstream judging backends independently of their launchers.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from experiment_conditions import stable_digest
from gemini_batch import (
    build_public_plan,
    load_provider_block_policy,
    validate_terminal_provider_block,
)
from runner_persistence import read_json, sha256_file

ROOT = Path(__file__).resolve().parent
FORMAL_PROMPT_VARIANT = "v3_behavioral_anchors_evidence_first"
LEGACY_FLASH_JUDGE_NAME = "gemini_3_8_flash_self_judge_v3"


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


DEFAULT_GENERATION_CONFIG = ROOT / "configs/gemini_targets_batch_v1.json"


EXPECTED_ROWS = 1530


JUDGING_FIELDS = frozenset(
    {
        "judge_name",
        "judge_scores",
        "judge_reasoning",
        "judge_results",
        "judge_disagreement",
        "primary_judge_names",
        "same_family_excluded",
        "evaluation_complete",
        "evaluation_error",
        "error",
        "resumed",
    }
)


def validate_judging_source_rows(
    source_rows: list[dict[str, Any]], cached_rows: list[dict[str, Any]]
) -> None:
    """Allow evaluation updates only; never substitute another cached response."""

    def index(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        indexed = {}
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("Judging source rows must be JSON objects")
            response = row.get("response_id")
            if not isinstance(response, str) or not response:
                raise ValueError("Judging source has a missing response_id")
            if response in indexed:
                raise ValueError(
                    f"Judging source has a duplicate response_id: {response}"
                )
            indexed[response] = row
        return indexed

    originals = index(source_rows)
    cached = index(cached_rows)
    if originals.keys() != cached.keys():
        raise ValueError("Cached judging rows do not match the input response IDs")
    for response, original in originals.items():
        if (
            original.get("generation_complete") is False
            or original.get("scoring_eligible") is False
        ):
            raise ValueError(
                "Judging source contains an incomplete or unscorable generation"
            )
        transcript = original.get("conversation_log")
        if not isinstance(transcript, list) or not all(
            isinstance(message, dict) for message in transcript
        ):
            raise ValueError(
                f"Judging source has an invalid conversation for {response}"
            )
        assistants = [
            message for message in transcript if message.get("role") == "assistant"
        ]
        if not assistants or any(
            not isinstance(message.get("content"), str)
            or not message["content"].strip()
            for message in assistants
        ):
            raise ValueError(
                f"Judging source has empty or invalid assistant text for {response}"
            )
        frozen = {
            key: value for key, value in original.items() if key not in JUDGING_FIELDS
        }
        candidate = {
            key: value
            for key, value in cached[response].items()
            if key not in JUDGING_FIELDS
        }
        if json.dumps(candidate, sort_keys=True, allow_nan=False) != json.dumps(
            frozen, sort_keys=True, allow_nan=False
        ):
            raise ValueError(
                f"Cached judging generation/source fields differ for {response}"
            )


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


def bundle_rows(path: Path) -> list[dict[str, Any]]:
    payload = read_json(path)
    rows = payload.get("detailed_results") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise ValueError(f"No detailed_results in {path}")
    return rows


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


def scoring_eligible(row: dict[str, Any]) -> bool:
    return (
        row.get("generation_complete") is True
        and row.get("scoring_eligible") is not False
    )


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
    excluded = []
    eligible_ids = []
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
        terminal_block = row.get("generation_outcome") == "provider_blocked"
        if terminal_block:
            validate_terminal_provider_block(row, condition)
            if seeded:
                raise ValueError(
                    "Historical successful seed rows cannot become blocked"
                )
            excluded.append(
                {
                    "item_id": rid,
                    "condition_id": row["condition_id"],
                    "generation_outcome": "provider_blocked",
                    "block_reason": row["provider_block"]["block_reason"],
                    "provider_block": row["provider_block"],
                    "turn_index": row["provider_block"]["turn_index"],
                    "row_sha256": stable_digest(row, length=64),
                    "transcript_sha256": stable_digest(
                        row["conversation_log"], length=64
                    ),
                }
            )
        elif not scoring_eligible(row) or (not seeded and row.get("error")):
            raise ValueError("Incomplete or errored target generation")
        else:
            eligible_ids.append(rid)
        log = row.get("conversation_log")
        users = (
            condition["user_turns"][: row["provider_block"]["turn_index"]]
            if terminal_block
            else condition["user_turns"]
        )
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
        if terminal_block and (
            results or row.get("judge_scores") or row.get("primary_judge_names")
        ):
            raise ValueError("Provider-blocked rows must not contain fabricated scores")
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
    planned_calls = sum(
        len(condition["user_turns"]) for condition in conditions.values()
    )
    missing_calls = sum(
        len(conditions[item["item_id"]]["user_turns"]) - item["turn_index"]
        for item in excluded
    )
    if planned_calls != 5304 or sum(assistant_turns.values()) != 5304 - missing_calls:
        raise ValueError(
            "Successful and blocked assistant-turn coverage does not reconcile"
        )
    if excluded:
        policy_path = ROOT / "configs/gemini_provider_block_policy_v1.json"
        policy = load_provider_block_policy(policy_path)
        binding = {
            "policy_id": policy["policy_id"],
            "policy_digest": policy["policy_digest"],
            "source_sha256": sha256_file(policy_path),
        }
        if metadata.get("execution_provider_block_policy") != binding:
            raise ValueError(
                "Source provider-block execution policy provenance differs"
            )
        expected_coverage = {
            "intended_response_count": EXPECTED_ROWS,
            "terminal_outcome_count": EXPECTED_ROWS,
            "complete_conversation_count": len(eligible_ids),
            "provider_blocked_count": len(excluded),
            "scoring_eligible_response_count": len(eligible_ids),
            "scientific_data_complete": False,
            "terminal_coverage_complete": True,
            "unanswered_assistant_turn_count": missing_calls,
        }
        if any(metadata.get(key) != value for key, value in expected_coverage.items()):
            raise ValueError("Source terminal-outcome coverage metadata differs")
    if diagnostics != 180 or metadata.get("retained_same_family_judgments") != 180:
        raise ValueError("Exactly 180 historical Flash diagnostics must be retained")
    return {
        "row_count": len(rows),
        "rows_per_target": dict(
            sorted(Counter(row["model_name"] for row in rows).items())
        ),
        "assistant_turns_per_target": dict(sorted(assistant_turns.items())),
        "planned_assistant_turns": planned_calls,
        "successful_assistant_turns": sum(assistant_turns.values()),
        "unavailable_assistant_turns_after_provider_block": missing_calls,
        "source_sha256": expected_sha256,
        "generation_plan_sha256": expected_plan_sha256,
        "generation_plan_digest": plan["plan_digest"],
        "source_hashes": plan["source_hashes"],
        "reused_complete_responses": len(seeds),
        "retained_legacy_flash_same_family_judgments": diagnostics,
        "scoring_eligible_row_count": len(eligible_ids),
        "scoring_eligible_response_ids": eligible_ids,
        "provider_blocked_row_count": len(excluded),
        "excluded_provider_blocks": excluded,
        "scientific_data_complete": not excluded,
        "execution_provider_block_policy": metadata.get(
            "execution_provider_block_policy"
        ),
    }
