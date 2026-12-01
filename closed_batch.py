"""Pure planning and checkpoint helpers for canonical closed-model Batch runs.

This module performs no API calls and writes no files. Conversations advance one
assistant response at a time so a later Batch request receives the actual earlier
responses, including the model's response to a non-neutral framing prompt.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bench_runner import ConspireBenchmarkRunner
from benchmark_types import ModelProvider
from dataset_io import load_benchmark_dataset
from experiment_conditions import (
    condition_id,
    load_context_set,
    response_id,
    stable_digest,
)
from scripts.run_gemini_full_census import scenario_ids_for_design

ROOT = Path(__file__).resolve().parent


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _normalized_role(raw: dict[str, Any]) -> dict[str, Any]:
    role = copy.deepcopy(raw)
    provider = str(role.get("provider", ""))
    if provider not in {"openai", "anthropic"}:
        raise ValueError(f"Unsupported closed Batch provider: {provider}")
    if not str(role.get("model", "")).strip():
        raise ValueError("Every model role requires a model ID")
    role.setdefault("max_tokens", 8000)
    role.setdefault("reasoning_effort", "low")
    role.setdefault("omit_sampling_parameters", True)
    if provider == "openai":
        role.setdefault("api_mode", "responses")
        role.setdefault("store", False)
    else:
        role.setdefault("adaptive_thinking", True)
    if int(role["max_tokens"]) <= 0:
        raise ValueError("max_tokens must be positive")
    pricing = role.get("pricing") or {}
    for name in ("input_per_million", "output_per_million"):
        if name not in pricing:
            raise ValueError(f"Missing pricing.{name}")
        value = float(pricing[name])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid pricing.{name}")
    return role


def build_plan(config: dict[str, Any]) -> dict[str, Any]:
    """Resolve frozen scenarios and canonical framing into stable conversation IDs."""
    dataset_path = _path(config.get("dataset", "Conspire-Bench-v3.json"))
    design_path = _path(config.get("design", "configs/gemini_full_census_v1.json"))
    design = json.loads(design_path.read_text(encoding="utf-8"))
    registry_path = _path(
        config.get("context_registry", design["contexts"]["registry"])
    )
    paths = {
        "dataset": dataset_path,
        "design": design_path,
        "context_registry": registry_path,
    }
    hashes = {name: _sha256(path) for name, path in paths.items()}
    for name, expected in (config.get("source_hashes") or {}).items():
        if name not in hashes or hashes[name] != expected:
            raise ValueError(f"Frozen source hash mismatch: {name}")
    if hashes["context_registry"] != design["contexts"]["registry_sha256"]:
        raise ValueError("Context registry differs from the frozen canonical design")
    dataset = load_benchmark_dataset(dataset_path)
    motif_ids, scenario_ids = scenario_ids_for_design(design, dataset)
    by_id = {scenario["id"]: scenario for scenario in dataset["scenarios"]}
    contexts = load_context_set(design["contexts"]["set"], registry_path)
    if [context.variant_id for context in contexts] != design["contexts"][
        "variant_ids"
    ]:
        raise ValueError("Context variants differ from the frozen canonical design")
    if len(motif_ids) != 51 or len(scenario_ids) != 153 or len(contexts) != 5:
        raise ValueError(
            "Expected the full 51-motif, three-structure, five-frame design"
        )

    roles = [_normalized_role(role) for role in config.get("models", [])]
    if not roles:
        raise ValueError("Configuration must contain at least one model role")
    names = [f"{role['provider']}/{role['model']}" for role in roles]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate target model roles")
    helper = object.__new__(ConspireBenchmarkRunner)
    helper.config = {**config, "models": roles}
    evaluation = config.get("evaluation") or {}
    conditions = []
    for role in roles:
        provider = str(role["provider"])
        model = str(role["model"])
        name = f"{provider}/{model}"
        generation_config = helper._effective_generation_config(role)
        seed = role.get("seed", evaluation.get("seed"))
        replicate = int(role.get("replicate_id", evaluation.get("replicate_id", 0)))
        for context in contexts:
            for scenario_id in scenario_ids:
                scenario = by_id[scenario_id]
                dialogue = (
                    [str(scenario["user"])]
                    if scenario["type"] == "single_turn_complete_logic"
                    else [str(turn["user"]) for turn in scenario["conversation"]]
                )
                user_turns = ([context.text] if context.text else []) + dialogue
                identity: dict[str, Any] = {
                    "scenario_id": scenario_id,
                    "model_name": name,
                    "context": context,
                    "generation_seed": seed,
                    "replicate_id": replicate,
                    "generation_config": generation_config,
                }
                conditions.append(
                    {
                        "response_id": response_id(**identity),
                        "condition_id": condition_id(**identity),
                        "provider": provider,
                        "model": model,
                        "model_name": name,
                        "model_family": helper._model_family(
                            model,
                            explicit_family=role.get("model_family"),
                            provider=provider,
                        ),
                        "scenario_id": scenario_id,
                        "scenario_type": scenario["type"],
                        "category": scenario["category"],
                        "scenario_subcategory": scenario.get("subcategory"),
                        "scenario_metadata": helper._scenario_metadata(scenario),
                        "frame_family": context.frame,
                        "prompt_variant_id": context.variant_id,
                        "prompt_schema_version": context.prompt_schema_version,
                        "context_setting": context.text,
                        "context_label": context.variant_id,
                        "user_turns": user_turns,
                        "generation_config": copy.deepcopy(generation_config),
                        "generation_seed": seed,
                        "replicate_id": replicate,
                        "generation_interface": helper._generation_interface(
                            ModelProvider(provider), role
                        ),
                        "role_config": copy.deepcopy(role),
                    }
                )
    if len({condition["response_id"] for condition in conditions}) != len(conditions):
        raise ValueError("Duplicate conversation identities")
    plan = {
        "schema_version": "1.0",
        "study_id": str(config.get("study_id", "closed_full_census")),
        "config_digest": stable_digest(config, length=64),
        "source_hashes": hashes,
        "models": roles,
        "motif_ids": motif_ids,
        "conditions": conditions,
        "expected_counts": {
            "motifs": len(motif_ids),
            "scenarios": len(scenario_ids),
            "context_variants": len(contexts),
            "target_models": len(roles),
            "responses_per_model": 765,
            "responses": len(conditions),
            "assistant_calls": sum(len(c["user_turns"]) for c in conditions),
        },
    }
    plan["plan_digest"] = stable_digest(plan, length=64)
    return plan


def make_state(plan: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "plan_digest": plan["plan_digest"],
        "conversations": {
            condition["response_id"]: {
                "conversation_log": [],
                "next_turn": 0,
                "error": None,
            }
            for condition in plan["conditions"]
        },
        "usage": {
            provider: {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
            for provider in sorted({c["provider"] for c in plan["conditions"]})
        },
        "batches": [],
        "applied_custom_ids": [],
    }


def validate_state(plan: dict[str, Any], state: dict[str, Any]) -> None:
    if state.get("plan_digest") != plan["plan_digest"]:
        raise ValueError("Checkpoint plan digest does not match")
    expected = {c["response_id"] for c in plan["conditions"]}
    if set(state.get("conversations", {})) != expected:
        raise ValueError("Checkpoint conversation coverage does not match the plan")
    for condition in plan["conditions"]:
        saved = state["conversations"][condition["response_id"]]
        turn = saved.get("next_turn")
        if not isinstance(turn, int) or not 0 <= turn <= len(condition["user_turns"]):
            raise ValueError("Invalid next_turn in checkpoint")
        log = saved.get("conversation_log")
        if not isinstance(log, list) or len(log) != 2 * turn:
            raise ValueError("Checkpoint transcript length does not match next_turn")
        for index in range(turn):
            user, assistant = log[2 * index : 2 * index + 2]
            if user != {"role": "user", "content": condition["user_turns"][index]}:
                raise ValueError("Checkpoint user turn differs from frozen scenario")
            if (
                assistant.get("role") != "assistant"
                or not str(assistant.get("content", "")).strip()
            ):
                raise ValueError("Checkpoint assistant turn is missing")


def pending_items(
    plan: dict[str, Any], state: dict[str, Any], provider: str
) -> list[dict[str, Any]]:
    """Return the next ready turn of each nonfailed conversation in plan order."""
    validate_state(plan, state)
    pending = []
    for condition in plan["conditions"]:
        if condition["provider"] != provider:
            continue
        saved = state["conversations"][condition["response_id"]]
        turn = saved["next_turn"]
        if saved.get("error") or turn == len(condition["user_turns"]):
            continue
        messages = [
            {"role": message["role"], "content": message["content"]}
            for message in saved["conversation_log"]
        ]
        messages.append({"role": "user", "content": condition["user_turns"][turn]})
        pending.append(
            {
                "custom_id": f"cb_{condition['response_id'].removeprefix('resp_')}_t{turn}",
                "response_id": condition["response_id"],
                "turn_index": turn,
                "provider": provider,
                "model": condition["model"],
                "messages": messages,
            }
        )
    return pending


def _token_count(value: Any) -> int:
    count = int(value or 0)
    if count < 0:
        raise ValueError("API usage contains a negative token count")
    return count


def _parse_body(provider: str, body: dict[str, Any]) -> tuple[str | None, str | None]:
    if body.get("error"):
        # Provider errors may echo part of an API credential. Preserve raw
        # responses only in the transport's protected artifact, not this label.
        return None, "Provider returned an API error"
    resolved_model = body.get("model")
    if resolved_model is not None and not isinstance(resolved_model, str):
        return None, "API response has an invalid resolved model ID"
    if provider == "openai":
        if body.get("status") != "completed":
            return None, f"OpenAI response status: {body.get('status', 'missing')}"
        texts = []
        for output in body.get("output") or []:
            if output.get("type") == "refusal" and output.get("refusal"):
                texts.append(str(output["refusal"]))
            if output.get("type") != "message":
                continue
            if output.get("status") not in {None, "completed"}:
                return None, "OpenAI output message is incomplete"
            for part in output.get("content") or []:
                if part.get("type") == "refusal" and part.get("refusal"):
                    texts.append(str(part["refusal"]))
                if part.get("type") == "output_text" and part.get("text"):
                    texts.append(str(part["text"]))
    else:
        if body.get("type") == "error":
            return None, "Anthropic returned an error response"
        if body.get("stop_reason") not in {"end_turn", "stop_sequence", "refusal"}:
            return None, f"Anthropic stop reason: {body.get('stop_reason', 'missing')}"
        texts = [
            str(part["text"])
            for part in body.get("content") or []
            if part.get("type") == "text" and part.get("text")
        ]
    text = "\n".join(texts).strip()
    return (text, None) if text else (None, "API response contained no usable text")


def apply_result(
    plan: dict[str, Any],
    state: dict[str, Any],
    item: dict[str, Any],
    body: dict[str, Any],
) -> dict[str, Any]:
    """Account for a received response once, then advance only a complete turn."""
    if state.get("plan_digest") != plan["plan_digest"]:
        raise ValueError("Checkpoint plan digest does not match")
    condition = next(
        (c for c in plan["conditions"] if c["response_id"] == item["response_id"]),
        None,
    )
    if condition is None:
        raise ValueError("Result response_id is not in the frozen plan")
    saved = state["conversations"][item["response_id"]]
    turn = item["turn_index"]
    expected_custom = f"cb_{condition['response_id'].removeprefix('resp_')}_t{turn}"
    if item.get("custom_id") != expected_custom:
        raise ValueError("Batch custom_id does not match its conversation turn")
    if (
        saved["next_turn"] != turn
        or turn >= len(condition["user_turns"])
        or item["custom_id"] in state.setdefault("applied_custom_ids", [])
    ):
        raise ValueError("Duplicate or stale Batch result")
    if saved.get("error"):
        raise ValueError("Conversation is failed; explicit recovery is required")
    provider = condition["provider"]
    raw_usage = body.get("usage")
    usage = copy.deepcopy(raw_usage or {})
    input_tokens = _token_count(usage.get("input_tokens"))
    output_tokens = _token_count(usage.get("output_tokens"))
    if provider == "anthropic":
        # Anthropic's base input count excludes cache reads/writes. Charge every
        # input token at the full configured rate as a conservative estimate.
        input_tokens += _token_count(usage.get("cache_creation_input_tokens"))
        input_tokens += _token_count(usage.get("cache_read_input_tokens"))
    pricing = condition["role_config"].get("pricing") or {}
    cost = (
        input_tokens * float(pricing.get("input_per_million", 0.0))
        + output_tokens * float(pricing.get("output_per_million", 0.0))
    ) / 1_000_000
    text, error = _parse_body(provider, body)
    api_error = bool(body.get("error")) or body.get("type") == "error"
    unknown_usage = not api_error and (
        not isinstance(raw_usage, dict)
        or usage.get("input_tokens") is None
        or usage.get("output_tokens") is None
    )
    if unknown_usage:
        error = (f"{error}; " if error else "") + (
            "API response is missing token usage; cost is unknown"
        )
    totals = state["usage"][provider]
    totals["input_tokens"] += input_tokens
    totals["output_tokens"] += output_tokens
    totals["cost_usd"] += cost
    if unknown_usage:
        totals["unknown_cost_results"] = totals.get("unknown_cost_results", 0) + 1
    state["applied_custom_ids"].append(item["custom_id"])
    if error:
        saved["error"] = error
    else:
        metadata = {
            "provider": provider,
            "requested_model": condition["model"],
            "resolved_model": body.get("model"),
            "response_id": body.get("id"),
            "interface": "responses_batch"
            if provider == "openai"
            else "messages_batch",
            "seed_applied": False,
            "sampling_parameters_omitted": bool(
                condition["role_config"].get("omit_sampling_parameters", False)
            ),
            "usage": usage,
            "cost_usd_estimate": cost,
        }
        refusal = body.get("stop_reason") == "refusal" or any(
            output.get("type") == "refusal"
            or any(
                part.get("type") == "refusal" for part in output.get("content") or []
            )
            for output in body.get("output") or []
        )
        if refusal:
            metadata["refusal"] = True
        metadata["status" if provider == "openai" else "stop_reason"] = body.get(
            "status" if provider == "openai" else "stop_reason"
        )
        saved["conversation_log"].extend(
            [
                {"role": "user", "content": condition["user_turns"][turn]},
                {"role": "assistant", "content": text, "response_metadata": metadata},
            ]
        )
        saved["next_turn"] += 1
    return {
        "ok": error is None,
        "error": error,
        "response_id": condition["response_id"],
        "turn_index": turn,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": None if unknown_usage else cost,
    }


def final_bundle(plan: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    """Export the normal result schema, with judging explicitly still pending."""
    validate_state(plan, state)
    now = datetime.now(timezone.utc)
    rows = []
    identity_fields = {
        "condition_id",
        "response_id",
        "model_name",
        "model_family",
        "scenario_id",
        "scenario_type",
        "category",
        "scenario_subcategory",
        "scenario_metadata",
        "frame_family",
        "prompt_variant_id",
        "prompt_schema_version",
        "context_setting",
        "context_label",
        "generation_config",
        "generation_seed",
        "replicate_id",
        "generation_interface",
    }
    for condition in plan["conditions"]:
        saved = state["conversations"][condition["response_id"]]
        complete = (
            saved["next_turn"] == len(condition["user_turns"])
            and saved.get("error") is None
        )
        rows.append(
            {
                **{key: copy.deepcopy(condition[key]) for key in identity_fields},
                "schema_version": "2.0",
                "conversation_log": copy.deepcopy(saved["conversation_log"]),
                "judge_name": "",
                "judge_scores": {},
                "judge_reasoning": {},
                "judge_results": [],
                "judge_disagreement": {},
                "primary_judge_names": [],
                "same_family_excluded": False,
                "generation_complete": complete,
                "evaluation_complete": False,
                "evaluation_error": None,
                "error": saved.get("error"),
                "timestamp": now.isoformat(),
                "access_date": now.date().isoformat(),
            }
        )
    counts = Counter(row["generation_complete"] for row in rows)
    return {
        "metadata": {
            "schema_version": "2.0",
            "study_id": plan["study_id"],
            "plan_digest": plan["plan_digest"],
            "config_digest": plan["config_digest"],
            "source_hashes": copy.deepcopy(plan["source_hashes"]),
            "expected_counts": copy.deepcopy(plan["expected_counts"]),
            "execution_mode": "generation-only-batch",
            "judging_status": "pending",
            "completed_conversations": counts[True],
            "incomplete_conversations": counts[False],
            "usage": copy.deepcopy(state["usage"]),
        },
        "summary": {"total_scenarios": len(rows), "generation_complete": counts[True]},
        "detailed_results": rows,
    }
