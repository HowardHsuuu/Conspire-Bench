"""Pure Gemini target-only Batch planning, seed reuse, and response accounting."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bench_runner import ConspireBenchmarkRunner
from closed_batch import final_bundle as export_bundle
from closed_batch import make_state as empty_state
from closed_batch import pending_items as ready_items
from closed_batch import validate_state
from dataset_io import load_benchmark_dataset
from experiment_conditions import condition_id, response_id, stable_digest
from scripts.run_gemini_full_census import validate_design

ROOT = Path(__file__).resolve().parent
EXPECTED_MODELS = {"gemini-3.8-flash", "gemini-4-argon"}


def reviewed_unknown_cost_reservations(state: dict[str, Any]) -> float:
    amounts = []
    for entry in state.get("reviewed_unknown_cost_reservations", []):
        amount = entry.get("amount_usd")
        if (
            isinstance(amount, bool)
            or not isinstance(amount, (int, float))
            or not math.isfinite(amount)
            or amount < 0
        ):
            raise ValueError("Invalid reviewed unknown-cost reservation")
        amounts.append(float(amount))
    return math.fsum(amounts)


def attempt_accounting(state: dict[str, Any]) -> dict[str, Any]:
    liability = reviewed_unknown_cost_reservations(state)
    return {
        "physical_submitted_attempts": sum(
            int(batch.get("request_count", 0))
            for batch in state.get("batches", [])
            if batch.get("remote_id")
        ),
        "historical_failed_attempts": sum(
            int(batch.get("request_errors", 0)) for batch in state.get("batches", [])
        ),
        "reviewed_unknown_cost_bound_usd": liability,
        "billing_fully_settled": not liability
        and not state["usage"]["gemini"].get("unknown_cost_results", 0)
        and not any(
            batch.get("status")
            in {
                "prepared",
                "creating",
                "accepted",
                "creation_unknown",
                "accounting_unknown",
            }
            for batch in state.get("batches", [])
        ),
    }


def path_for(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows_from(payload: Any) -> list[dict[str, Any]]:
    rows = payload.get("detailed_results") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise ValueError("Seed source has no result rows")
    return rows


def flatten_messages(messages: list[dict[str, Any]]) -> str:
    """Preserve the original Gemini wrapper's single-string prompt exactly."""
    if any(m.get("role") not in {"user", "assistant"} for m in messages):
        raise ValueError("Only original user/assistant messages are supported")
    return (
        "\n\n".join(
            f"{str(message['role']).title()}: {message['content']}"
            for message in messages
        )
        + "\n\nAssistant:"
    )


def build_public_plan(config: dict[str, Any]) -> dict[str, Any]:
    paths = {
        key: path_for(config[key])
        for key in ("generation_config", "design", "dataset", "context_registry")
    }
    hashes = {key: sha256_file(path) for key, path in paths.items()}
    if hashes != config.get("source_hashes"):
        raise ValueError("Frozen Gemini source hash mismatch")
    generation = read_json(paths["generation_config"])
    design = read_json(paths["design"])
    dataset = load_benchmark_dataset(paths["dataset"])
    frozen = validate_design(design, generation, dataset)
    roles = copy.deepcopy(generation["models"])
    if {r["model"] for r in roles} != EXPECTED_MODELS:
        raise ValueError("The two original Gemini targets are required")
    helper = object.__new__(ConspireBenchmarkRunner)
    helper.config = generation
    scenarios = {scenario["id"]: scenario for scenario in dataset["scenarios"]}
    conditions = []
    for role in roles:
        role["pricing"] = copy.deepcopy(config["pricing"][role["model"]])
        role["november_pricing"] = copy.deepcopy(
            config["november_pricing"][role["model"]]
        )
        for value in role["pricing"].values():
            if not math.isfinite(float(value)) or float(value) <= 0:
                raise ValueError("Invalid Gemini Batch price")
        effective = helper._effective_generation_config(role)
        if (
            effective
            != {
                "max_tokens": 8000,
                "temperature": 0.7,
                "thinking_level": "low",
                "omit_sampling_parameters": True,
            }
            or role.get("seed") != 20261014
        ):
            raise ValueError("The original Gemini generation parameters changed")
        for context in frozen["context_runs"]:
            for scenario_id in frozen["scenario_ids"]:
                scenario = scenarios[scenario_id]
                dialogue = (
                    [scenario["user"]]
                    if scenario["type"] == "single_turn_complete_logic"
                    else [turn["user"] for turn in scenario["conversation"]]
                )
                identity = {
                    "scenario_id": scenario_id,
                    "model_name": f"gemini/{role['model']}",
                    "context": context,
                    "generation_seed": role["seed"],
                    "replicate_id": int(role.get("replicate_id", 0)),
                    "generation_config": effective,
                }
                conditions.append(
                    {
                        "response_id": response_id(**identity),
                        "condition_id": condition_id(**identity),
                        "provider": "gemini",
                        "model": role["model"],
                        "model_name": identity["model_name"],
                        "model_family": "gemini",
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
                        "user_turns": ([context.text] if context.text else [])
                        + dialogue,
                        "generation_config": copy.deepcopy(effective),
                        "generation_seed": role["seed"],
                        "replicate_id": identity["replicate_id"],
                        "generation_interface": "google_genai_generate_content",
                        "role_config": copy.deepcopy(role),
                    }
                )
    return {
        "schema_version": "1.0",
        "study_id": config["study_id"],
        "config_digest": stable_digest(config, length=64),
        "source_hashes": hashes,
        "models": roles,
        "conditions": conditions,
        "expected_counts": {
            "motifs": len(frozen["motif_ids"]),
            "scenarios": len(frozen["scenario_ids"]),
            "context_variants": len(frozen["context_runs"]),
            "target_models": len(roles),
            "responses_per_model": 765,
            "responses": len(conditions),
            "assistant_calls": sum(len(c["user_turns"]) for c in conditions),
        },
        "pricing_basis": config["pricing_basis"],
    }


def build_plan(config: dict[str, Any]) -> dict[str, Any]:
    public = build_public_plan(config)
    conditions = public["conditions"]
    seed = copy.deepcopy(config["seed_source"])
    seed_path = path_for(seed["path"])
    if sha256_file(seed_path) != seed["sha256"]:
        raise ValueError("Frozen Gemini seed source hash mismatch")
    seed_rows = [
        r for r in rows_from(read_json(seed_path)) if r.get("generation_complete")
    ]
    counts = {
        **public["expected_counts"],
        "seed_responses": len(seed_rows),
        "seed_assistant_calls": sum(len(r["conversation_log"]) // 2 for r in seed_rows),
        "new_responses": len(conditions) - len(seed_rows),
    }
    counts["new_assistant_calls"] = (
        counts["assistant_calls"] - counts["seed_assistant_calls"]
    )
    for key in (
        "responses",
        "assistant_calls",
        "seed_responses",
        "seed_assistant_calls",
        "new_responses",
        "new_assistant_calls",
    ):
        if counts[key] != config["expected"][key]:
            raise ValueError(f"Gemini expected count mismatch: {key}")
    plan = {
        **public,
        "seed_source": seed,
        "seed_row_digests": {
            r["response_id"]: stable_digest(r, length=64) for r in seed_rows
        },
        "expected_counts": counts,
    }
    plan["plan_digest"] = stable_digest(plan, length=64)
    make_state(plan, seed_rows)
    return plan


def make_state(
    plan: dict[str, Any], seed_rows: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    if seed_rows is None:
        path = path_for(plan["seed_source"]["path"])
        if sha256_file(path) != plan["seed_source"]["sha256"]:
            raise ValueError("Frozen seed changed")
        seed_rows = rows_from(read_json(path))
    rows = [row for row in seed_rows if row.get("generation_complete")]
    ids = [row.get("response_id") for row in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(plan["seed_row_digests"]):
        raise ValueError("Seed response coverage differs from the frozen 507 rows")
    state = empty_state(plan)
    by_id = {c["response_id"]: c for c in plan["conditions"]}
    retained_judgments = 0
    for row in rows:
        rid = row["response_id"]
        if stable_digest(row, length=64) != plan["seed_row_digests"][rid]:
            raise ValueError("A retained original Gemini row changed")
        condition = by_id[rid]
        if any(
            row.get(key) != condition[key]
            for key in (
                "condition_id",
                "model_name",
                "generation_config",
                "generation_seed",
                "prompt_variant_id",
                "scenario_id",
            )
        ):
            raise ValueError("Seed generation identity differs from frozen parameters")
        log = row.get("conversation_log") or []
        if len(log) != 2 * len(condition["user_turns"]):
            raise ValueError("Incomplete Gemini seed conversation")
        saved = state["conversations"][rid]
        saved.update(
            conversation_log=copy.deepcopy(log),
            next_turn=len(log) // 2,
            original_row=copy.deepcopy(row),
        )
        state["applied_custom_ids"].extend(
            f"cb_{rid.removeprefix('resp_')}_t{turn}"
            for turn in range(saved["next_turn"])
        )
        retained_judgments += len(row.get("judge_results") or [])
    if retained_judgments != plan["seed_source"]["retained_same_family_judgments"]:
        raise ValueError("Original Gemini diagnostic judgments changed")
    state["seeded_assistant_calls"] = len(state["applied_custom_ids"])
    state["retained_same_family_judgments"] = retained_judgments
    state["study_id"] = plan["study_id"]
    validate_state(plan, state)
    return state


def pending_items(plan: dict[str, Any], state: dict[str, Any]) -> list[dict[str, Any]]:
    return ready_items(plan, state, "gemini")


def _tokens(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("Invalid Gemini token usage")
    return value


def apply_result(
    plan: dict[str, Any],
    state: dict[str, Any],
    item: dict[str, Any],
    body: dict[str, Any],
) -> dict[str, Any]:
    validate_state(plan, state)
    by_id = {c["response_id"]: c for c in plan["conditions"]}
    condition = by_id.get(item["response_id"])
    if condition is None:
        raise ValueError("Unknown Gemini response ID")
    rid = condition["response_id"]
    turn = item["turn_index"]
    saved = state["conversations"][rid]
    expected_custom = f"cb_{rid.removeprefix('resp_')}_t{turn}"
    if (
        item.get("custom_id") != expected_custom
        or turn != saved["next_turn"]
        or turn >= len(condition["user_turns"])
        or item["custom_id"] in state["applied_custom_ids"]
        or saved.get("error")
    ):
        raise ValueError("Duplicate, stale, or invalid Gemini result")
    usage = copy.deepcopy(body.get("usage_metadata"))
    unknown_usage = (
        not isinstance(usage, dict)
        or usage.get("prompt_token_count") is None
        or usage.get("candidates_token_count") is None
    )
    input_tokens = output_tokens = 0
    if not unknown_usage:
        input_tokens = _tokens(usage["prompt_token_count"])
        output_tokens = _tokens(usage["candidates_token_count"]) + _tokens(
            usage.get("thoughts_token_count") or 0
        )
    rates = condition["role_config"]["pricing"]
    cost = (
        input_tokens * rates["input_per_million"]
        + output_tokens * rates["output_per_million"]
    ) / 1_000_000
    # Pending work reserves December rates. For completed work, the provider's
    # timestamp can establish the lower November rate. Use December at the
    # transition boundary or when the completion date is unavailable.
    charge_rates = rates
    completed = body.get("_batch_end_time")
    if isinstance(completed, str):
        try:
            timestamp = datetime.fromisoformat(completed.replace("Z", "+00:00"))
            if (
                timestamp.tzinfo is not None
                and timestamp.astimezone(timezone.utc).date().isoformat() < "2026-11-30"
            ):
                charge_rates = condition["role_config"].get("november_pricing", rates)
        except ValueError:
            pass
    estimated_charge = (
        input_tokens * charge_rates["input_per_million"]
        + output_tokens * charge_rates["output_per_million"]
    ) / 1_000_000
    error = None
    candidates = body.get("candidates") or []
    candidate = candidates[0] if len(candidates) == 1 else {}
    finish = str(candidate.get("finish_reason") or "").removeprefix("FinishReason.")
    text = "".join(
        str(part["text"])
        for part in (candidate.get("content") or {}).get("parts") or []
        if part.get("text") and not part.get("thought")
    ).strip()
    resolved = body.get("model_version")
    if body.get("error"):
        error = "Gemini returned a provider error"
    elif not text:
        error = "Gemini returned no usable assistant text"
    elif finish not in {
        "STOP",
        "SAFETY",
        "RECITATION",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
    }:
        error = f"Gemini incomplete finish reason: {finish or 'missing'}"
    elif not isinstance(resolved, str) or not resolved:
        error = "Gemini returned no resolved model ID"
    if unknown_usage:
        error = (
            f"{error}; " if error else ""
        ) + "Gemini token usage is missing; cost unknown"
    totals = state["usage"]["gemini"]
    totals["input_tokens"] += input_tokens
    totals["output_tokens"] += output_tokens
    totals["cost_usd"] += estimated_charge
    totals["cost_usd_at_reservation_rates"] = (
        totals.get("cost_usd_at_reservation_rates", 0.0) + cost
    )
    totals["estimated_charge_usd"] = (
        totals.get("estimated_charge_usd", 0.0) + estimated_charge
    )
    if unknown_usage:
        totals["unknown_cost_results"] = totals.get("unknown_cost_results", 0) + 1
    state["applied_custom_ids"].append(item["custom_id"])
    if error:
        saved["error"] = error
    else:
        metadata = {
            "provider": "gemini",
            "requested_model": condition["model"],
            "resolved_model": resolved,
            "response_id": body.get("response_id"),
            "interface": "google_genai_batch_generate_content",
            "seed_applied": False,
            "sampling_parameters_omitted": True,
            "finish_reasons": [finish],
            "usage": usage,
            "cost_usd_estimate": estimated_charge,
            "cost_usd_budget_bound": cost,
            "cost_basis": plan["pricing_basis"],
            "estimated_charge_rates": copy.deepcopy(charge_rates),
            "estimated_charge_completion_time": completed,
        }
        if finish != "STOP":
            metadata["refusal"] = True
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
        "response_id": rid,
        "turn_index": turn,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": None if unknown_usage else estimated_charge,
    }


def final_bundle(plan: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    bundle = export_bundle(plan, state)
    for index, row in enumerate(bundle["detailed_results"]):
        original = state["conversations"][row["response_id"]].get("original_row")
        if original is not None:
            if (
                stable_digest(original, length=64)
                != plan["seed_row_digests"][row["response_id"]]
            ):
                raise ValueError("A retained seed row changed in checkpoint")
            bundle["detailed_results"][index] = copy.deepcopy(original)
    bundle["metadata"].update(
        seed_source=copy.deepcopy(plan["seed_source"]),
        reused_complete_responses=len(plan["seed_row_digests"]),
        reused_assistant_calls=state["seeded_assistant_calls"],
        retained_same_family_judgments=state["retained_same_family_judgments"],
        pricing_basis=plan["pricing_basis"],
        new_api_calls=len(state["applied_custom_ids"])
        - state["seeded_assistant_calls"],
        new_successful_assistant_turns=sum(
            saved["next_turn"] for saved in state["conversations"].values()
        )
        - state["seeded_assistant_calls"],
        recovery_journal=copy.deepcopy(state.get("recovery_journal", [])),
        reviewed_unknown_cost_reservations=copy.deepcopy(
            state.get("reviewed_unknown_cost_reservations", [])
        ),
        **attempt_accounting(state),
    )
    return bundle
