"""Pure Gemini target-only Batch planning, seed reuse, and response accounting."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from datetime import datetime, timedelta, timezone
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
ACTIVE_BATCH_STATES = {
    "prepared",
    "creating",
    "accepted",
    "creation_unknown",
    "accounting_unknown",
}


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


def batch_request_body(item: dict[str, Any], role: dict[str, Any]) -> dict[str, Any]:
    return {
        "contents": [
            {"role": "user", "parts": [{"text": flatten_messages(item["messages"])}]}
        ],
        "config": {
            "max_output_tokens": role["max_tokens"],
            "thinking_config": {"thinking_level": role["thinking_level"]},
        },
        "metadata": {"key": item["custom_id"]},
    }


def batch_reservation_usd(item: dict[str, Any], role: dict[str, Any]) -> float:
    upper_input = len(flatten_messages(item["messages"]).encode("utf-8")) + 256 + 1024
    rates = role["pricing"]
    return (
        upper_input * rates["input_per_million"]
        + role["max_tokens"] * rates["output_per_million"]
    ) / 1_000_000


def reconcile_transient_batch(
    plan: dict[str, Any],
    state: dict[str, Any],
    batch_id: str,
    records: list[dict[str, Any]],
    requests: list[dict[str, Any]],
    payload: list[dict[str, Any]],
    remote: dict[str, Any],
    policy: dict[str, Any],
    *,
    budget_cap_usd: float = 30.0,
    artifact_hashes: dict[str, str] | None = None,
    reviewed_at: str | None = None,
) -> dict[str, Any]:
    """Prove a stopped batch's failed turns before authorizing bounded retries.

    The batch is undone and replayed in memory. Every successful turn, seed,
    historical fee liability, and prior manual/automatic review is preserved.
    """
    from api_retry_policy import can_retry, classify_batch_record, retry_delay_seconds

    def deny(reason: str, **details: Any) -> dict[str, Any]:
        return {"recovered": False, "reason": reason, "state": None, **details}

    if not math.isfinite(budget_cap_usd) or not 0 < budget_cap_usd <= 30:
        raise ValueError("Gemini recovery cannot increase the US$30 cap")
    if int(policy.get("max_total_attempts", 0)) != 3:
        raise ValueError("The authorized retry policy requires three total attempts")
    if any(
        batch.get("status") in {"creating", "creation_unknown"}
        for batch in state["batches"]
    ):
        return deny("unknown_submission_requires_review")
    candidates = [
        batch for batch in state["batches"] if batch.get("local_id") == batch_id
    ]
    if len(candidates) != 1:
        raise ValueError("The failed batch ID is missing or duplicated")
    batch = candidates[0]
    blocker = state.get("blocked") or {}
    if (
        batch.get("status") != "accounting_unknown"
        or not batch.get("remote_id")
        or blocker.get("type") != "paid_result_requires_review"
        or blocker.get("local_id") != batch_id
    ):
        return deny("not_a_known_logical_result_failure")
    if any(
        entry.get("original_batch_id") == batch_id
        for entry in state.get("recovery_journal", [])
    ):
        return deny("batch_already_reviewed")
    if (
        remote.get("name") != batch["remote_id"]
        or remote.get("state")
        not in {
            "JOB_STATE_SUCCEEDED",
            "JOB_STATE_PARTIALLY_SUCCEEDED",
            "JOB_STATE_FAILED",
            "JOB_STATE_EXPIRED",
        }
        or (remote.get("dest") or {}).get("inlined_responses") != records
    ):
        raise ValueError("The archived result is not a known terminal batch")
    by_key = {request["item"]["custom_id"]: request for request in requests}
    keys = [(record.get("metadata") or {}).get("key") for record in records]
    if (
        len(by_key) != len(requests)
        or len(keys) != len(set(keys))
        or set(keys) != set(by_key)
        or batch.get("custom_ids")
        != [request["item"]["custom_id"] for request in requests]
        or len(requests) != batch.get("request_count")
    ):
        raise ValueError("Transient review request/result coverage mismatch")
    digest = hashlib.sha256(
        json.dumps(
            {"model": batch["model"], "requests": payload},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    if digest != batch["request_sha256"] or payload != [
        request["body"] for request in requests
    ]:
        raise ValueError("Transient review payload hash or manifest changed")
    failed_records = [record for record in records if record.get("error")]
    if not failed_records:
        return deny("no_explicit_transient_result_errors")
    classifications = {
        record["metadata"]["key"]: classify_batch_record("gemini", record)
        for record in failed_records
    }
    if any(not result["retryable"] for result in classifications.values()):
        return deny(
            "non_transient_result_requires_review", classifications=classifications
        )
    failed_ids = {
        by_key[record["metadata"]["key"]]["item"]["response_id"]
        for record in failed_records
    }
    if {
        rid for rid, saved in state["conversations"].items() if saved.get("error")
    } != failed_ids:
        return deny("unreviewed_output_or_generation_error")
    if failed_ids.intersection(plan["seed_row_digests"]):
        raise ValueError("Recovery must never regenerate a retained seed response")
    role = next(role for role in plan["models"] if role["model"] == batch["model"])
    before = copy.deepcopy(state)
    for record in records:
        request = by_key[record["metadata"]["key"]]
        item = request["item"]
        saved = before["conversations"][item["response_id"]]
        expected_turn = item["turn_index"] + (0 if record.get("error") else 1)
        if (
            saved["next_turn"] != expected_turn
            or before["applied_custom_ids"].count(item["custom_id"]) != 1
        ):
            raise ValueError(
                "An archived failed/successful turn advanced or was duplicated"
            )
        saved["conversation_log"] = saved["conversation_log"][: 2 * item["turn_index"]]
        saved.update(next_turn=item["turn_index"], error=None)
        before["applied_custom_ids"].remove(item["custom_id"])
    ready = {item["custom_id"]: item for item in pending_items(plan, before)}
    reserved = 0.0
    for request in requests:
        item = request["item"]
        if (
            item.get("model") != batch["model"]
            or ready.get(item["custom_id"]) != item
            or request["body"] != batch_request_body(item, role)
        ):
            raise ValueError(
                "Transient review request differs from the frozen ready turn"
            )
        reserved += batch_reservation_usd(item, role)
    if not math.isclose(
        reserved, batch["reservation_usd"], rel_tol=1e-10, abs_tol=1e-10
    ):
        raise ValueError("The original batch spending reservation changed")
    for record in records:
        item = by_key[record["metadata"]["key"]]["item"]
        body = copy.deepcopy(record.get("response") or {})
        if record.get("error"):
            body["error"] = {"present": True}
        body["_batch_end_time"] = remote.get("end_time")
        result = apply_result(plan, before, item, body)
        if not result["ok"] and not record.get("error"):
            return deny("unreviewed_output_or_generation_error")
    if (
        before["conversations"] != state["conversations"]
        or before["applied_custom_ids"] != state["applied_custom_ids"]
    ):
        raise ValueError(
            "Archived batch replay does not reproduce the stopped checkpoint"
        )
    timestamp = datetime.fromisoformat(
        (reviewed_at or datetime.now(timezone.utc).isoformat()).replace("Z", "+00:00")
    )
    if timestamp.tzinfo is None:
        raise ValueError("Recovery review time must include a timezone")
    failures = []
    for record in failed_records:
        item = by_key[record["metadata"]["key"]]["item"]
        attempts = sum(
            item["custom_id"] in historical.get("custom_ids", [])
            for historical in state["batches"]
            if historical.get("remote_id")
        )
        if not can_retry(policy, attempts):
            return deny(
                "retry_attempts_exhausted",
                custom_id=item["custom_id"],
                physical_attempts=attempts,
            )
        if any(
            item["custom_id"] in other.get("custom_ids", [])
            and other.get("status") in ACTIVE_BATCH_STATES
            for other in state["batches"]
            if other.get("local_id") != batch_id
        ):
            return deny(
                "another_attempt_is_already_in_flight", custom_id=item["custom_id"]
            )
        delay = retry_delay_seconds(policy, attempts)
        failures.append(
            {
                "custom_id": item["custom_id"],
                "response_id": item["response_id"],
                "turn_index": item["turn_index"],
                "error_code": classifications[item["custom_id"]].get("error_code"),
                "physical_attempts_before_retry": attempts,
                "next_attempt_number": attempts + 1,
                "delay_seconds": delay,
                "not_before": (timestamp + timedelta(seconds=delay)).isoformat(),
                "unknown_cost_bound_usd": batch_reservation_usd(item, role),
            }
        )
    failures.sort(key=lambda item: item["custom_id"])
    binding = {
        "before_state_digest": stable_digest(state, length=64),
        "batch_id": batch_id,
        "request_sha256": batch["request_sha256"],
        "policy_digest": policy["policy_digest"],
        "artifact_sha256": artifact_hashes or {},
        "failed_custom_ids": [entry["custom_id"] for entry in failures],
    }
    review_id = "gemini_auto_recovery_" + stable_digest(binding, length=24)
    proposed = copy.deepcopy(state)
    for failure in failures:
        proposed["conversations"][failure["response_id"]]["error"] = None
        proposed["applied_custom_ids"].remove(failure["custom_id"])
    liability = math.fsum(entry["unknown_cost_bound_usd"] for entry in failures)
    reviewed = next(
        entry for entry in proposed["batches"] if entry["local_id"] == batch_id
    )
    reviewed.update(
        status="reviewed_transient_error",
        recovery_review_id=review_id,
        reviewed_error_custom_ids=[entry["custom_id"] for entry in failures],
        reviewed_unknown_cost_bound_usd=liability,
        successful_requests_preserved=len(records) - len(failures),
    )
    proposed.setdefault("reviewed_unknown_cost_reservations", []).extend(
        {
            "liability_id": stable_digest(
                {"batch_id": batch_id, "custom_id": failure["custom_id"]}
            ),
            "review_id": review_id,
            "batch_id": batch_id,
            "remote_id": batch["remote_id"],
            "custom_id": failure["custom_id"],
            "response_id": failure["response_id"],
            "turn_index": failure["turn_index"],
            "amount_usd": failure["unknown_cost_bound_usd"],
            "settlement_status": "unsettled",
            "reason": "transient_error_without_response_or_usage",
        }
        for failure in failures
    )
    pending_gate = proposed.get("reviewed_recovery_gate") or {}
    retained_gate = [
        entry
        for entry in pending_gate.get("items", [])
        if proposed["conversations"][entry["response_id"]]["next_turn"]
        <= entry["turn_index"]
        and entry["custom_id"] not in {failure["custom_id"] for failure in failures}
    ]
    proposed["reviewed_recovery_gate"] = {
        "review_id": review_id,
        "status": "pending",
        "items": retained_gate + copy.deepcopy(failures),
    }
    record = {
        "review_id": review_id,
        "recovery_kind": "automatic_transient_batch",
        **binding,
        "policy_id": policy["policy_id"],
        "original_batch_id": batch_id,
        "remote_id": batch["remote_id"],
        "original_blocker": copy.deepcopy(state["blocked"]),
        "original_batch_request_count": batch["request_count"],
        "successful_requests_preserved": len(records) - len(failures),
        "failed_requests": copy.deepcopy(failures),
        "unknown_cost_bound_usd": liability,
        "reviewed_at": timestamp.isoformat(),
    }
    proposed.setdefault("recovery_journal", []).append(record)
    proposed["blocked"] = None
    proposed.pop("retry_policy_stop_reason", None)
    proposed.pop("retry_policy_review_error", None)
    exposure = (
        float(proposed["usage"]["gemini"]["cost_usd"])
        + math.fsum(
            entry["reservation_usd"]
            for entry in proposed["batches"]
            if entry["status"] in ACTIVE_BATCH_STATES
        )
        + reviewed_unknown_cost_reservations(proposed)
    )
    if exposure + liability > budget_cap_usd + 1e-9:
        return deny(
            "retry_budget_cap_reached",
            budget_exposure_usd=exposure,
            additional_retry_reservation_usd=liability,
        )
    return {
        "recovered": True,
        "reason": "bounded_transient_retry_authorized",
        "state": proposed,
        "review_id": review_id,
        "recovery_record": record,
        "reviewed_at": timestamp.isoformat(),
        "failed_request_count": len(failures),
        "unknown_cost_bound_retained_usd": liability,
    }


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
        execution_retry_policy=copy.deepcopy(state.get("execution_retry_policy")),
        reviewed_unknown_cost_reservations=copy.deepcopy(
            state.get("reviewed_unknown_cost_reservations", [])
        ),
        **attempt_accounting(state),
    )
    return bundle
