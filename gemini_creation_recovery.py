"""Gemini creation diagnostics and the two explicitly reviewed 429 recoveries.

These helpers validate archived proof and checkpoint bindings before changing
local creation bookkeeping. They perform no provider request; the coordinator
still owns POST intent, caps, retries and uncertain-submission handling.
"""

from __future__ import annotations

import copy
import hashlib
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from experiment_conditions import stable_digest
from gemini_batch import (
    ACTIVE_BATCH_STATES as ACTIVE,
)
from gemini_batch import (
    batch_request_body as request_body,
)
from gemini_batch import (
    batch_reservation_usd as reservation_usd,
)
from gemini_batch import (
    pending_items,
    read_json,
    reviewed_unknown_cost_reservations,
    sha256_file,
)
from runner_persistence import atomic_write, json_bytes, utc_now


def safe_error(error: Exception) -> dict[str, Any]:
    code = getattr(error, "code", getattr(error, "status_code", None))
    return {
        "type": type(error).__name__,
        "http_status": code if isinstance(code, int) else None,
    }


def creation_diagnostics(error: Exception) -> dict[str, Any]:
    """Keep actionable quota fields while discarding arbitrary error text."""
    from api_retry_policy import classify_exception

    result = {
        **safe_error(error),
        "classification": classify_exception("gemini", error),
    }
    body = getattr(error, "details", None)
    if body is None:
        body = getattr(error, "response_json", None)
    if body is None:
        body = getattr(error, "body", None)
    violations = []
    delays = []

    def visit(value):
        if isinstance(value, dict):
            entry = {}
            for source, target in (
                ("quotaMetric", "quota_metric"),
                ("quota_metric", "quota_metric"),
                ("quotaId", "quota_id"),
                ("quota_id", "quota_id"),
            ):
                token = value.get(source)
                if isinstance(token, str) and re.fullmatch(
                    r"[A-Za-z0-9._/-]{1,200}", token
                ):
                    entry[target] = token
            if entry:
                violations.append(entry)
            delay = value.get("retryDelay", value.get("retry_delay"))
            if isinstance(delay, str) and re.fullmatch(r"[0-9]+(?:\.[0-9]+)?s", delay):
                delays.append(float(delay[:-1]))
            for nested in value.values():
                if isinstance(nested, (dict, list)):
                    visit(nested)
        elif isinstance(value, list):
            for nested in value:
                visit(nested)

    visit(body)
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if headers:
        try:
            delay = float(headers.get("retry-after", "nan"))
            if math.isfinite(delay) and delay >= 0:
                delays.append(delay)
        except (ValueError, TypeError):
            pass
    result["quota_violations"] = violations
    result["retry_after_seconds"] = max(delays) if delays else None
    if delays and max(delays) > 3600:
        result["classification"] = {
            **result["classification"],
            "retryable": False,
            "reason": "provider_retry_delay_exceeds_execution_bound",
        }
    return result


def active_reservations(state: dict[str, Any]) -> float:
    return sum(
        batch["reservation_usd"]
        for batch in state["batches"]
        if batch["status"] in ACTIVE
    )


def budget_exposure(state: dict[str, Any]) -> float:
    return (
        float(state["usage"]["gemini"]["cost_usd"])
        + active_reservations(state)
        + reviewed_unknown_cost_reservations(state)
    )


def validate_prepared_batch(
    batch: dict[str, Any],
    payload: list[dict[str, Any]],
    requests: list[dict[str, Any]],
    plan: dict[str, Any],
    state: dict[str, Any],
) -> None:
    digest = hashlib.sha256(
        json_bytes({"model": batch["model"], "requests": payload})
    ).hexdigest()
    if digest != batch["request_sha256"]:
        raise ValueError("Prepared Gemini payload SHA-256 mismatch")
    ids = [record["item"]["custom_id"] for record in requests]
    if (
        len(ids) != len(set(ids))
        or ids != batch["custom_ids"]
        or len(ids) != batch["request_count"]
        or len(payload) != len(ids)
    ):
        raise ValueError("Prepared Gemini request coverage mismatch")
    ready = {item["custom_id"]: item for item in pending_items(plan, state)}
    role = next(role for role in plan["models"] if role["model"] == batch["model"])
    reserved = 0.0
    for record, body in zip(requests, payload, strict=True):
        item = record["item"]
        if (
            item.get("model") != batch["model"]
            or ready.get(item["custom_id"]) != item
            or record["body"] != body
            or body != request_body(item, role)
        ):
            raise ValueError("Prepared Gemini request differs from original ready turn")
        reserved += reservation_usd(item, role)
    if not math.isclose(
        reserved, batch["reservation_usd"], rel_tol=1e-10, abs_tol=1e-10
    ):
        raise ValueError("Prepared Gemini spending reservation mismatch")


def validate_rejected_creation_lookup(
    plan: dict[str, Any],
    batch: dict[str, Any],
    output: Path,
    original_state_sha256: str,
    *,
    clock: Callable[[], str] = utc_now,
) -> Path:
    """Require a fresh, exhaustive GET-only observation bound to this payload."""
    lookup_path = output / "rejected_creation_lookup.json"
    lookup = read_json(lookup_path)
    age = (
        datetime.fromisoformat(clock().replace("Z", "+00:00"))
        - datetime.fromisoformat(lookup["observed_at"].replace("Z", "+00:00"))
    ).total_seconds()
    if (
        lookup.get("read_only_batch_list") is not True
        or lookup.get("pagination_complete") is not True
        or lookup.get("active_jobs") != 0
        or lookup.get("target") != batch["local_id"]
        or lookup.get("matching_rejected_display_name") != []
        or lookup.get("state_sha256") != original_state_sha256
        or lookup.get("request_sha256") != batch["request_sha256"]
        or lookup.get("plan_digest") != plan["plan_digest"]
        or not 0 <= age <= 900
        or not isinstance(lookup.get("jobs_seen"), int)
        or lookup["jobs_seen"] < 1
        or read_json(output / "plan.json") != plan
    ):
        raise ValueError("Rejected-creation lookup is stale, incomplete, or unbound")
    return lookup_path


def resume_rejected_429(
    plan: dict[str, Any],
    state: dict[str, Any],
    output: Path,
    local_id: str,
    cap: float,
    original_state_sha256: str,
    save,
    *,
    clock: Callable[[], str] = utc_now,
) -> None:
    """Authorize one diagnostic POST only after a complete negative job lookup."""
    blocker = state.get("blocked") or {}
    candidates = [b for b in state["batches"] if b.get("local_id") == local_id]
    if len(candidates) != 1:
        raise ValueError("Rejected creation batch is missing or duplicated")
    batch = candidates[0]
    if (
        blocker.get("type") != "submission_failed_no_automatic_retry"
        or blocker.get("local_id") != local_id
        or (blocker.get("details") or {}).get("http_status") != 429
        or set(blocker.get("details") or {}) != {"type", "http_status"}
        or (blocker.get("details") or {}).get("type") != "ClientError"
        or batch.get("status") != "rejected_for_review"
        or batch.get("remote_id")
        or batch.get("creation_attempts")
        or not batch.get("create_started_at")
        or any(b.get("status") in ACTIVE for b in state["batches"])
    ):
        raise ValueError("Only a definitive legacy first HTTP429 rejection qualifies")
    lookup_path = validate_rejected_creation_lookup(
        plan, batch, output, original_state_sha256, clock=clock
    )
    payload = read_json(output / batch["payload_file"])
    requests = read_json(output / batch["manifest_file"])
    validate_prepared_batch(batch, payload, requests, plan, state)
    if budget_exposure(state) + batch["reservation_usd"] > cap + 1e-9:
        raise ValueError("Rejected creation retry exceeds the unchanged budget cap")
    before = copy.deepcopy(state)
    review_id = "gemini_creation_429_" + stable_digest(
        {
            "state_sha256": original_state_sha256,
            "lookup_sha256": sha256_file(lookup_path),
            "request_sha256": batch["request_sha256"],
            "local_id": local_id,
        },
        length=24,
    )
    record = {
        "review_id": review_id,
        "original_blocker": copy.deepcopy(blocker),
        "before_state_sha256": original_state_sha256,
        "lookup_sha256": sha256_file(lookup_path),
        "request_sha256": batch["request_sha256"],
        "local_id": local_id,
        "authorized_next_creation_attempt": 2,
        "reviewed_at": clock(),
    }
    audit_path = output / "recoveries" / (review_id + ".json")
    if audit_path.exists():
        prior = read_json(audit_path)
        record["reviewed_at"] = prior.get("reviewed_at")
    for suffix, value in ((".before_state.json", before), (".json", record)):
        path = output / "recoveries" / (review_id + suffix)
        if path.exists() and read_json(path) != value:
            raise ValueError(
                "Rejected creation audit already exists with different data"
            )
        if not path.exists():
            atomic_write(path, value)
    batch["creation_attempts"] = [
        {
            "attempt_number": 1,
            "started_at": batch["create_started_at"],
            "status": "definitively_rejected",
            "diagnostics": copy.deepcopy(blocker["details"]),
            "legacy_diagnostic_unavailable": True,
        }
    ]
    batch.update(
        status="prepared",
        creation_resume_review_id=review_id,
        creation_retry_not_before=clock(),
    )
    state.setdefault("creation_recovery_journal", []).append(record)
    state["blocked"] = None
    save()


def resume_reviewed_429_once(
    plan: dict[str, Any],
    state: dict[str, Any],
    output: Path,
    local_id: str,
    cap: float,
    original_state_sha256: str,
    save,
    *,
    clock: Callable[[], str] = utc_now,
) -> None:
    """After new user consent, permit only the final third creation attempt."""
    blocker = state.get("blocked") or {}
    candidates = [b for b in state["batches"] if b.get("local_id") == local_id]
    if len(candidates) != 1:
        raise ValueError("Reviewed creation batch is missing or duplicated")
    batch = candidates[0]
    attempts = batch.get("creation_attempts") or []
    details = blocker.get("details") or {}
    classification = details.get("classification") or {}
    if (
        blocker.get("type") != "submission_failed_no_automatic_retry"
        or blocker.get("local_id") != local_id
        or details.get("type") != "ClientError"
        or details.get("http_status") != 429
        or classification.get("retryable") is not False
        or classification.get("reason") != "nontransient_account_or_request_failure"
        or details.get("quota_violations") != []
        or details.get("retry_after_seconds") is not None
        or batch.get("status") != "rejected_for_review"
        or batch.get("remote_id")
        or batch.get("creation_final_resume_review_id")
        or len(attempts) != 2
        or [a.get("attempt_number") for a in attempts] != [1, 2]
        or any(
            a.get("status") != "definitively_rejected"
            or a.get("remote_id")
            or (a.get("diagnostics") or {}).get("http_status") != 429
            for a in attempts
        )
        or attempts[0].get("legacy_diagnostic_unavailable") is not True
        or attempts[1].get("diagnostics") != details
        or not batch.get("creation_resume_review_id")
        or any(b.get("status") in ACTIVE for b in state["batches"])
        or any(
            (output / "batches" / (local_id + suffix)).exists()
            for suffix in (".remote.json", ".results.json")
        )
    ):
        raise ValueError("Only the reviewed second HTTP429 rejection qualifies")

    prior_id = batch["creation_resume_review_id"]
    prior_path = output / "recoveries" / (prior_id + ".json")
    prior = read_json(prior_path)
    prior_before_path = output / "recoveries" / (prior_id + ".before_state.json")
    prior_before = read_json(prior_before_path)
    if (
        prior.get("local_id") != local_id
        or prior.get("authorized_next_creation_attempt") != 2
        or prior.get("request_sha256") != batch["request_sha256"]
        or prior.get("before_state_sha256") != sha256_file(prior_before_path)
        or prior not in state.get("creation_recovery_journal", [])
    ):
        raise ValueError("Previous creation recovery proof is incomplete")
    bookkeeping = {"batches", "blocked", "creation_recovery_journal"}
    if {k: v for k, v in state.items() if k not in bookkeeping} != {
        k: v for k, v in prior_before.items() if k not in bookkeeping
    }:
        raise ValueError(
            "Successful results or accounting changed after reviewed rejection"
        )
    before_batches = {b["local_id"]: b for b in prior_before["batches"]}
    current_batches = {b["local_id"]: b for b in state["batches"]}
    if set(before_batches) != set(current_batches) or any(
        b != before_batches[name]
        for name, b in current_batches.items()
        if name != local_id
    ):
        raise ValueError("Other batches changed after reviewed rejection")
    creation_fields = {
        "creation_attempts",
        "creation_resume_review_id",
        "creation_retry_not_before",
        "create_started_at",
    }
    if {k: v for k, v in batch.items() if k not in creation_fields} != {
        k: v for k, v in before_batches[local_id].items() if k not in creation_fields
    }:
        raise ValueError("Reviewed batch identity or result state changed")
    lookup_path = validate_rejected_creation_lookup(
        plan, batch, output, original_state_sha256, clock=clock
    )
    payload = read_json(output / batch["payload_file"])
    requests = read_json(output / batch["manifest_file"])
    validate_prepared_batch(batch, payload, requests, plan, state)
    if budget_exposure(state) + batch["reservation_usd"] > cap + 1e-9:
        raise ValueError("Final creation retry exceeds the unchanged budget cap")

    before = copy.deepcopy(state)
    review_id = "gemini_creation_final_429_" + stable_digest(
        {
            "state_sha256": original_state_sha256,
            "lookup_sha256": sha256_file(lookup_path),
            "request_sha256": batch["request_sha256"],
            "local_id": local_id,
        },
        length=24,
    )
    record = {
        "review_id": review_id,
        "original_blocker": copy.deepcopy(blocker),
        "before_state_sha256": original_state_sha256,
        "lookup_sha256": sha256_file(lookup_path),
        "request_sha256": batch["request_sha256"],
        "local_id": local_id,
        "prior_review_id": prior_id,
        "prior_review_sha256": sha256_file(prior_path),
        "preserved_creation_attempts_sha256": hashlib.sha256(
            json_bytes(attempts)
        ).hexdigest(),
        "authorized_next_creation_attempt": 3,
        "maximum_total_creation_attempts": 3,
        "reviewed_at": clock(),
    }
    audit_path = output / "recoveries" / (review_id + ".json")
    if audit_path.exists():
        record["reviewed_at"] = read_json(audit_path).get("reviewed_at")
    for suffix, value in ((".before_state.json", before), (".json", record)):
        path = output / "recoveries" / (review_id + suffix)
        if path.exists() and read_json(path) != value:
            raise ValueError("Final creation recovery audit differs from saved proof")
        if not path.exists():
            atomic_write(path, value)
    batch.update(
        status="prepared",
        creation_final_resume_review_id=review_id,
        creation_retry_not_before=clock(),
    )
    state.setdefault("creation_recovery_journal", []).append(record)
    state["blocked"] = None
    save()
