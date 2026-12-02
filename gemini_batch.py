"""Pure Gemini target-only Batch planning, seed reuse, and response accounting."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, cast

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


PROVIDER_BLOCK_ERROR = "Provider blocked prompt (OTHER); no assistant response"
PROVIDER_BLOCK_BILLING_DOC = (
    "https://aistudio.google.com/docs/billing#am-i-charged-for-failed-requests"
)


def load_provider_block_policy(path: str | Path) -> dict[str, Any]:
    policy = read_json(Path(path))
    expected = {
        "policy_id": "gemini_provider_block_terminal_v1",
        "provider": "gemini",
        "block_reasons": ["OTHER"],
        "require_no_candidates": True,
        "retry_provider_blocks": False,
        "outcome": "provider_blocked",
        "billing_status": "documented_unbilled",
        "billing_documentation_url": PROVIDER_BLOCK_BILLING_DOC,
    }
    if policy != expected:
        raise ValueError("Unsupported or changed Gemini provider-block policy")
    return {**policy, "policy_digest": stable_digest(policy, length=64)}


def confirmed_other_prompt_block(record: dict[str, Any]) -> bool:
    """Only a returned prompt block without candidates qualifies for quarantine."""
    body = record.get("response")
    if record.get("error") or not isinstance(body, dict) or not body:
        return False
    feedback = body.get("prompt_feedback")
    if (
        not isinstance(feedback, dict)
        or feedback.get("block_reason") != "OTHER"
        or body.get("candidates") not in (None, [])
        or body.get("error")
        or not isinstance(body.get("model_version"), str)
        or not body["model_version"]
    ):
        return False
    usage = body.get("usage_metadata") or {}
    if not isinstance(usage, dict):
        return False
    return all(
        usage.get(key) in (None, 0)
        for key in ("candidates_token_count", "thoughts_token_count")
    )


def validate_terminal_provider_block(
    row: dict[str, Any], condition: dict[str, Any]
) -> dict[str, Any]:
    """Validate an explicit terminal block; never infer one from a generic error."""
    block = row.get("provider_block")
    if (
        row.get("generation_outcome") != "provider_blocked"
        or row.get("generation_complete") is not False
        or row.get("scoring_eligible") is not False
        or row.get("error") != PROVIDER_BLOCK_ERROR
        or not isinstance(block, dict)
        or block.get("block_reason") != "OTHER"
        or row.get("judge_scores")
        or row.get("judge_results")
        or row.get("evaluation_complete")
    ):
        raise ValueError("Invalid terminal provider-block outcome")
    for key in (
        "response_id",
        "condition_id",
        "model_name",
        "scenario_id",
        "prompt_variant_id",
        "generation_config",
        "generation_seed",
    ):
        if key in condition and row.get(key) != condition[key]:
            raise ValueError("Provider-block identity differs from frozen condition")
    turn = block.get("turn_index")
    log = row.get("conversation_log")
    if (
        isinstance(turn, bool)
        or not isinstance(turn, int)
        or not 0 <= turn < len(condition["user_turns"])
        or not isinstance(log, list)
        or len(log) != 2 * turn
    ):
        raise ValueError("Invalid provider-block transcript prefix")
    for index in range(turn):
        user, assistant = log[2 * index : 2 * index + 2]
        if (
            user != {"role": "user", "content": condition["user_turns"][index]}
            or assistant.get("role") != "assistant"
            or not str(assistant.get("content") or "").strip()
        ):
            raise ValueError("Provider-block transcript differs from frozen history")
    custom_id = f"cb_{condition['response_id'].removeprefix('resp_')}_t{turn}"
    raw = block.get("raw_record")
    if (
        not isinstance(raw, dict)
        or not confirmed_other_prompt_block(raw)
        or (raw.get("metadata") or {}).get("key") != custom_id
        or block.get("custom_id") != custom_id
        or block.get("raw_record_sha256") != stable_digest(raw, length=64)
        or block.get("response_sha256") != stable_digest(raw["response"], length=64)
        or block.get("billing_status") != "documented_unbilled"
        or block.get("estimated_charge_usd") != 0.0
        or block.get("billing_documentation_url") != PROVIDER_BLOCK_BILLING_DOC
        or not str(block.get("local_batch_id") or "").startswith("conspire_gemini_")
        or not str(block.get("remote_batch_id") or "").startswith("batches/")
    ):
        raise ValueError("Provider-block raw response or billing provenance changed")
    for key in ("request_sha256", "source_artifact_sha256"):
        digest = block.get(key)
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)
        ):
            raise ValueError("Provider-block source hash is missing or invalid")
    return block


def terminal_coverage(plan: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    complete = blocked = omitted_turns = 0
    for condition in plan["conditions"]:
        saved = state["conversations"][condition["response_id"]]
        if saved.get("provider_block"):
            validate_terminal_provider_block(
                {
                    **condition,
                    "generation_outcome": "provider_blocked",
                    "generation_complete": False,
                    "scoring_eligible": False,
                    "provider_block": saved["provider_block"],
                    "conversation_log": saved["conversation_log"],
                    "error": saved["error"],
                },
                condition,
            )
            blocked += 1
            omitted_turns += len(condition["user_turns"]) - saved["next_turn"]
        elif not saved.get("error") and saved["next_turn"] == len(
            condition["user_turns"]
        ):
            complete += 1
    return {
        "intended_response_count": len(plan["conditions"]),
        "terminal_outcome_count": complete + blocked,
        "complete_conversation_count": complete,
        "provider_blocked_count": blocked,
        "scoring_eligible_response_count": complete,
        "unanswered_assistant_turn_count": omitted_turns,
        "terminal_coverage_complete": complete + blocked == len(plan["conditions"]),
        "scientific_data_complete": complete == len(plan["conditions"]),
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
    policy: dict[str, Any] | None,
    *,
    provider_block_policy: dict[str, Any] | None = None,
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
    if policy is not None and int(policy.get("max_total_attempts", 0)) != 3:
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
    known_logical_blocker = (
        blocker.get("type") == "paid_result_requires_review"
        and blocker.get("local_id") == batch_id
    )
    # Older runners could overwrite a proven result-error blocker before the
    # terminal batch's full reservation was reconciled. Only one already-applied
    # accounting-unknown batch may be considered; the archived replay below must
    # still prove every success and failure before any state or fee changes.
    budget_migration_candidate = (
        blocker.get("type") == "budget_invariant_breach"
        and batch.get("status") == "accounting_unknown"
        and bool(batch.get("applied_at"))
        and batch.get("request_errors", 0) > 0
        and [
            entry.get("local_id")
            for entry in state["batches"]
            if entry.get("status") == "accounting_unknown"
        ]
        == [batch_id]
    )
    if (
        batch.get("status") not in {"accounting_unknown", "completed"}
        or not batch.get("remote_id")
        or not (known_logical_blocker or budget_migration_candidate)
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
    block_records = (
        [record for record in records if confirmed_other_prompt_block(record)]
        if provider_block_policy
        else []
    )
    transient_records = [record for record in records if record.get("error")]
    failed_records = transient_records + block_records
    if not failed_records:
        return deny("no_explicit_transient_result_errors")
    classifications = {
        record["metadata"]["key"]: classify_batch_record("gemini", record)
        for record in transient_records
    }
    if transient_records and (
        policy is None
        or any(not result["retryable"] for result in classifications.values())
    ):
        return deny(
            "non_transient_result_requires_review", classifications=classifications
        )
    failed_ids = {
        by_key[record["metadata"]["key"]]["item"]["response_id"]
        for record in failed_records
    }
    if {
        rid
        for rid, saved in state["conversations"].items()
        if saved.get("error") and not saved.get("provider_block")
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
        expected_turn = item["turn_index"] + (
            0 if item["response_id"] in failed_ids else 1
        )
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
    block_accounting = {}
    for record in records:
        item = by_key[record["metadata"]["key"]]["item"]
        body = copy.deepcopy(record.get("response") or {})
        if record.get("error"):
            body["error"] = {"present": True}
        body["_batch_end_time"] = remote.get("end_time")
        result = apply_result(plan, before, item, body)
        if record in block_records:
            block_accounting[item["custom_id"]] = result
        if not result["ok"] and item["response_id"] not in failed_ids:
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
    for record in transient_records:
        transient_policy = cast(dict[str, Any], policy)
        item = by_key[record["metadata"]["key"]]["item"]
        attempts = sum(
            item["custom_id"] in historical.get("custom_ids", [])
            for historical in state["batches"]
            if historical.get("remote_id")
        )
        if not can_retry(transient_policy, attempts):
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
        delay = retry_delay_seconds(transient_policy, attempts)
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
        "policy_digest": policy["policy_digest"] if policy else None,
        "provider_block_policy_digest": (provider_block_policy or {}).get(
            "policy_digest"
        ),
        "artifact_sha256": artifact_hashes or {},
        "failed_custom_ids": sorted(
            record["metadata"]["key"] for record in failed_records
        ),
    }
    review_id = "gemini_auto_recovery_" + stable_digest(binding, length=24)
    proposed = copy.deepcopy(state)
    for failure in failures:
        proposed["conversations"][failure["response_id"]]["error"] = None
        proposed["applied_custom_ids"].remove(failure["custom_id"])
    quarantines = []
    for raw in block_records:
        block_policy = cast(dict[str, Any], provider_block_policy)
        item = by_key[raw["metadata"]["key"]]["item"]
        details = {
            "block_reason": "OTHER",
            "turn_index": item["turn_index"],
            "custom_id": item["custom_id"],
            "local_batch_id": batch_id,
            "remote_batch_id": batch["remote_id"],
            "raw_record": copy.deepcopy(raw),
            "raw_record_sha256": stable_digest(raw, length=64),
            "request_sha256": batch["request_sha256"],
            "response_sha256": stable_digest(raw["response"], length=64),
            "source_artifact_sha256": (artifact_hashes or {}).get("results"),
            "billing_status": "documented_unbilled",
            "estimated_charge_usd": 0.0,
            "billing_documentation_url": block_policy["billing_documentation_url"],
            "review_id": review_id,
        }
        saved = proposed["conversations"][item["response_id"]]
        saved["provider_block"] = details
        saved["error"] = PROVIDER_BLOCK_ERROR
        quarantines.append(
            {"response_id": item["response_id"], **copy.deepcopy(details)}
        )
    unknown_reconciled = sum(
        result["cost_usd"] is None for result in block_accounting.values()
    )
    totals = proposed["usage"]["gemini"]
    for result in block_accounting.values():
        if result["cost_usd"] is not None:
            totals["cost_usd"] -= result["cost_usd"]
            totals["estimated_charge_usd"] = (
                totals.get("estimated_charge_usd", 0) - result["cost_usd"]
            )
            totals["cost_usd_at_reservation_rates"] = (
                totals.get("cost_usd_at_reservation_rates", 0)
                - (
                    result["input_tokens"] * role["pricing"]["input_per_million"]
                    + result["output_tokens"] * role["pricing"]["output_per_million"]
                )
                / 1_000_000
            )
    unknown_count = totals.get("unknown_cost_results", 0)
    if unknown_count < unknown_reconciled:
        raise ValueError(
            "Provider block billing reconciliation exceeds unknown results"
        )
    totals["unknown_cost_results"] = unknown_count - unknown_reconciled
    liability = math.fsum(entry["unknown_cost_bound_usd"] for entry in failures)
    reviewed = next(
        entry for entry in proposed["batches"] if entry["local_id"] == batch_id
    )
    reviewed.update(
        status=(
            "reviewed_transient_and_provider_block"
            if quarantines and failures
            else "reviewed_provider_block"
            if quarantines
            else "reviewed_transient_error"
        ),
        recovery_review_id=review_id,
        reviewed_error_custom_ids=[entry["custom_id"] for entry in failures],
        reviewed_unknown_cost_bound_usd=liability,
        successful_requests_preserved=len(records) - len(failed_records),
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
        and not proposed["conversations"][entry["response_id"]].get("provider_block")
        and entry["custom_id"] not in {failure["custom_id"] for failure in failures}
    ]
    if retained_gate or failures:
        proposed["reviewed_recovery_gate"] = {
            "review_id": review_id,
            "status": "pending",
            "items": retained_gate + copy.deepcopy(failures),
        }
    elif pending_gate:
        proposed["reviewed_recovery_gate"] = {
            **pending_gate,
            "status": "complete",
            "completed_at": timestamp.isoformat(),
        }
    record = {
        "review_id": review_id,
        "recovery_kind": "provider_block_quarantine"
        if quarantines
        else "automatic_transient_batch",
        **binding,
        "policy_id": policy["policy_id"] if policy else None,
        "provider_block_policy_id": (provider_block_policy or {}).get("policy_id"),
        "original_batch_id": batch_id,
        "remote_id": batch["remote_id"],
        "original_blocker": copy.deepcopy(state["blocked"]),
        "original_batch_request_count": batch["request_count"],
        "successful_requests_preserved": len(records) - len(failed_records),
        "quarantined_provider_blocks": quarantines,
        "documented_unbilled_results_reconciled": len(quarantines),
        "known_charge_usd_reversed": math.fsum(
            result["cost_usd"] or 0.0 for result in block_accounting.values()
        ),
        "unknown_cost_results_reconciled": unknown_reconciled,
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
    terminal_coverage(plan, proposed)
    return {
        "recovered": True,
        "reason": "provider_blocks_quarantined"
        if quarantines
        else "bounded_transient_retry_authorized",
        "state": proposed,
        "review_id": review_id,
        "recovery_record": record,
        "reviewed_at": timestamp.isoformat(),
        "failed_request_count": len(failures),
        "provider_blocked_count": len(quarantines),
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
    return [
        item
        for item in ready_items(plan, state, "gemini")
        if not state["conversations"][item["response_id"]].get("provider_block")
    ]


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
    if not unknown_usage and isinstance(usage, dict):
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
    by_id = {condition["response_id"]: condition for condition in plan["conditions"]}
    for row in bundle["detailed_results"]:
        saved = state["conversations"][row["response_id"]]
        if saved.get("provider_block"):
            row.update(
                generation_outcome="provider_blocked",
                scoring_eligible=False,
                provider_block=copy.deepcopy(saved["provider_block"]),
            )
            validate_terminal_provider_block(row, by_id[row["response_id"]])
        elif not saved.get("original_row"):
            row.update(
                generation_outcome="complete"
                if row["generation_complete"]
                else "incomplete",
                scoring_eligible=bool(row["generation_complete"]),
            )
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
        execution_provider_block_policy=copy.deepcopy(
            state.get("execution_provider_block_policy")
        ),
        **terminal_coverage(plan, state),
        reviewed_unknown_cost_reservations=copy.deepcopy(
            state.get("reviewed_unknown_cost_reservations", [])
        ),
        **attempt_accounting(state),
    )
    return bundle
