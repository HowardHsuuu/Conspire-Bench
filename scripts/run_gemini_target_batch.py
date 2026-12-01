#!/usr/bin/env python3
"""Finish Gemini targets with durable, budget-bounded Batch jobs and no judging."""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import math
import re
import stat
import sys
import time
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from google.genai.types import InlinedRequestDict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiment_conditions import stable_digest  # noqa: E402
from gemini_batch import (  # noqa: E402
    ACTIVE_BATCH_STATES,
    apply_result,
    attempt_accounting,
    batch_request_body,
    batch_reservation_usd,
    build_plan,
    final_bundle,
    load_provider_block_policy,
    make_state,
    pending_items,
    read_json,
    reconcile_transient_batch,
    reviewed_unknown_cost_reservations,
    sha256_file,
    terminal_coverage,
    validate_state,
)
from scripts.run_closed_model_batch import (  # noqa: E402
    atomic_write,
    json_bytes,
    now,
)

DEFAULT_CONFIG = ROOT / "configs/gemini_targets_batch_v1.json"
DEFAULT_OUTPUT = ROOT / "results/gemini_targets_batch_v1_20261128"
ACTIVE = ACTIVE_BATCH_STATES
TERMINAL = {
    "JOB_STATE_SUCCEEDED",
    "JOB_STATE_PARTIALLY_SUCCEEDED",
    "JOB_STATE_FAILED",
    "JOB_STATE_CANCELLED",
    "JOB_STATE_EXPIRED",
}


def safe_error(error: Exception) -> dict[str, Any]:
    code = getattr(error, "code", getattr(error, "status_code", None))
    return {
        "type": type(error).__name__,
        "http_status": code if isinstance(code, int) else None,
    }


def request_body(item: dict[str, Any], role: dict[str, Any]) -> dict[str, Any]:
    return batch_request_body(item, role)


def reservation_usd(item: dict[str, Any], role: dict[str, Any]) -> float:
    return batch_reservation_usd(item, role)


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


def validate_rejected_creation_lookup(
    plan: dict[str, Any],
    batch: dict[str, Any],
    output: Path,
    original_state_sha256: str,
) -> Path:
    """Require a fresh, exhaustive GET-only observation bound to this payload."""
    lookup_path = output / "rejected_creation_lookup.json"
    lookup = read_json(lookup_path)
    age = (
        datetime.fromisoformat(now().replace("Z", "+00:00"))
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
        plan, batch, output, original_state_sha256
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
        "reviewed_at": now(),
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
        creation_retry_not_before=now(),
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
        plan, batch, output, original_state_sha256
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
        "reviewed_at": now(),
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
        creation_retry_not_before=now(),
    )
    state.setdefault("creation_recovery_journal", []).append(record)
    state["blocked"] = None
    save()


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


def recovery_candidates(
    state: dict[str, Any], candidates: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    gate = state.get("reviewed_recovery_gate")
    if not gate or gate.get("status") == "complete":
        return candidates
    items = gate.get("items") or []
    if gate.get("status") != "pending" or not items:
        raise ValueError("Invalid reviewed recovery gate")
    if all(
        state["conversations"][item["response_id"]].get("provider_block")
        or (
            state["conversations"][item["response_id"]]["next_turn"]
            > item["turn_index"]
            and not state["conversations"][item["response_id"]].get("error")
        )
        for item in items
    ):
        gate.update(status="complete", completed_at=now())
        return candidates
    timestamp = datetime.fromisoformat(now().replace("Z", "+00:00"))
    keys = {
        item["custom_id"]
        for item in items
        if not item.get("not_before")
        or datetime.fromisoformat(item["not_before"].replace("Z", "+00:00"))
        <= timestamp
    }
    return [item for item in candidates if item["custom_id"] in keys]


def recovery_wait_seconds(state: dict[str, Any], default_seconds: float) -> float:
    timestamp = datetime.fromisoformat(now().replace("Z", "+00:00"))
    for batch in state.get("batches", []):
        if batch.get("status") == "prepared" and batch.get("creation_retry_not_before"):
            delay = (
                datetime.fromisoformat(
                    batch["creation_retry_not_before"].replace("Z", "+00:00")
                )
                - timestamp
            ).total_seconds()
            if delay > 0:
                default_seconds = min(default_seconds, max(1.0, delay))
    gate = state.get("reviewed_recovery_gate") or {}
    if gate.get("status") != "pending":
        return default_seconds
    delays = []
    for item in gate.get("items", []):
        if (
            item.get("not_before")
            and state["conversations"][item["response_id"]]["next_turn"]
            <= item["turn_index"]
        ):
            delay = (
                datetime.fromisoformat(item["not_before"].replace("Z", "+00:00"))
                - timestamp
            ).total_seconds()
            if delay > 0:
                delays.append(delay)
    return min(default_seconds, max(1.0, min(delays))) if delays else default_seconds


def automatic_recovery(
    plan: dict[str, Any],
    state: dict[str, Any],
    output: Path,
    policy: dict[str, Any] | None,
    cap: float,
    save,
    provider_block_policy: dict[str, Any] | None = None,
) -> bool:
    """Commit an append-only offline review before enabling any paid retry."""
    blocker = state.get("blocked") or {}
    if blocker.get("type") not in {
        "paid_result_requires_review",
        "budget_invariant_breach",
    }:
        state["retry_policy_stop_reason"] = "not_a_known_logical_result_failure"
        save()
        return False
    try:
        if blocker.get("type") == "budget_invariant_breach":
            candidates = [
                batch
                for batch in state["batches"]
                if batch.get("status") == "accounting_unknown"
            ]
            if len(candidates) != 1:
                state["retry_policy_stop_reason"] = "ambiguous_budget_result_failure"
                save()
                return False
            batch = candidates[0]
        else:
            batch = next(
                batch
                for batch in state["batches"]
                if batch["local_id"] == blocker["local_id"]
            )
        paths = {
            "payload": output / batch["payload_file"],
            "manifest": output / batch["manifest_file"],
            "results": output / "batches" / (batch["local_id"] + ".results.json"),
            "remote": output / "batches" / (batch["local_id"] + ".remote.json"),
        }
        hashes = {key: sha256_file(path) for key, path in paths.items()}
        arguments = (
            plan,
            state,
            batch["local_id"],
            read_json(paths["results"]),
            read_json(paths["manifest"]),
            read_json(paths["payload"]),
            read_json(paths["remote"]),
            policy,
        )
        decision = reconcile_transient_batch(
            *arguments,
            budget_cap_usd=cap,
            artifact_hashes=hashes,
            reviewed_at=now(),
            provider_block_policy=provider_block_policy,
        )
        if not decision["recovered"]:
            state["retry_policy_stop_reason"] = decision["reason"]
            save()
            return False
        audit_path = output / "recoveries" / (decision["review_id"] + ".json")
        before_path = (
            output / "recoveries" / (decision["review_id"] + ".before_state.json")
        )
        if audit_path.exists():
            existing = read_json(audit_path)
            decision = reconcile_transient_batch(
                *arguments,
                budget_cap_usd=cap,
                artifact_hashes=hashes,
                reviewed_at=existing["reviewed_at"],
                provider_block_policy=provider_block_policy,
            )
            if not decision["recovered"] or existing != decision["recovery_record"]:
                raise ValueError(
                    "An existing recovery journal differs from its source checkpoint"
                )
        else:
            if before_path.exists() and read_json(before_path) != state:
                raise ValueError(
                    "An existing recovery snapshot differs from the current checkpoint"
                )
            if not before_path.exists():
                atomic_write(before_path, state)
            atomic_write(audit_path, decision["recovery_record"])
        if not before_path.exists() or read_json(before_path) != state:
            raise ValueError(
                "The durable recovery checkpoint snapshot is missing or altered"
            )
        state.clear()
        state.update(decision["state"])
        save()
        print(
            json.dumps(
                {
                    "event": "provider_block_quarantined"
                    if decision.get("provider_blocked_count")
                    else "bounded_transient_recovery_authorized",
                    "provider_blocked_count": decision.get("provider_blocked_count", 0),
                    "review_id": decision["review_id"],
                    "failed_requests_only": decision["failed_request_count"],
                    "unknown_cost_bound_retained_usd": decision[
                        "unknown_cost_bound_retained_usd"
                    ],
                }
            ),
            flush=True,
        )
        return True
    except Exception as error:
        state["retry_policy_stop_reason"] = "recovery_source_validation_failed"
        state["retry_policy_review_error"] = safe_error(error)
        save()
        return False


def summarize(
    plan: dict[str, Any], state: dict[str, Any], cap: float
) -> dict[str, Any]:
    conversations = state["conversations"]
    complete: Counter[str] = Counter()
    errors = 0
    for condition in plan["conditions"]:
        saved = conversations[condition["response_id"]]
        if saved.get("error") and not saved.get("provider_block"):
            errors += 1
        elif saved["next_turn"] == len(condition["user_turns"]):
            complete[condition["model_name"]] += 1
    usage = state["usage"]["gemini"]
    return {
        "study_id": plan["study_id"],
        "updated_at": now(),
        "completed_conversations": complete.total(),
        "rows_per_model": dict(complete),
        "expected_conversations": len(plan["conditions"]),
        "completed_assistant_calls": sum(
            saved["next_turn"] for saved in conversations.values()
        ),
        "new_successful_assistant_calls": sum(
            saved["next_turn"] for saved in conversations.values()
        )
        - state["seeded_assistant_calls"],
        "retained_conversations": len(plan["seed_row_digests"]),
        "retained_assistant_calls": state["seeded_assistant_calls"],
        "errored_conversations": errors,
        "budget_cap_usd": cap,
        "cost_usd": usage["cost_usd"],
        "cost_basis": plan["pricing_basis"],
        "estimated_charge_usd": usage.get("estimated_charge_usd", 0.0),
        "cost_usd_at_reservation_rates": usage.get(
            "cost_usd_at_reservation_rates", 0.0
        ),
        "pending_worst_case_usd": active_reservations(state),
        "total_budget_exposure_usd": budget_exposure(state),
        "scientific_data_complete": complete.total() == len(plan["conditions"])
        and not errors,
        "reviewed_recovery_gate": copy.deepcopy(state.get("reviewed_recovery_gate")),
        "execution_retry_policy": copy.deepcopy(state.get("execution_retry_policy")),
        "execution_provider_block_policy": copy.deepcopy(
            state.get("execution_provider_block_policy")
        ),
        **terminal_coverage(plan, state),
        "retry_policy_stop_reason": state.get("retry_policy_stop_reason"),
        **attempt_accounting(state),
        "blocked": state.get("blocked"),
        "first_formal_batch_verified": state.get("first_formal_batch_verified", False),
        "batches": [
            {
                key: batch.get(key)
                for key in (
                    "local_id",
                    "remote_id",
                    "model",
                    "status",
                    "remote_status",
                    "request_count",
                    "reservation_usd",
                    "create_started_at",
                )
            }
            for batch in state["batches"]
        ],
    }


class Transport:
    """Google SDK adapter: one attempt per HTTP call and no implicit paid retries."""

    def __init__(self):
        from google import genai
        from google.genai import types

        require_batch_metadata(types)
        credential = ROOT / ".local/gemini.api_key"
        if stat.S_IMODE(credential.stat().st_mode) != 0o600:
            raise ValueError(f"Credential permissions must be 600: {credential}")
        key = credential.read_text().strip()
        if not key:
            raise ValueError(f"Empty credential file: {credential}")
        self.client = genai.Client(
            api_key=key,
            vertexai=False,
            http_options=types.HttpOptions(
                timeout=90000, retry_options=types.HttpRetryOptions(attempts=1)
            ),
        )

    def model_available(self, model: str) -> bool:
        result = self.client.models.get(model=model)
        return str(result.name or "").removeprefix("models/") == model

    def create(
        self, batch: dict[str, Any], payload: list[dict[str, Any]], save
    ) -> dict[str, Any]:
        batch.update(status="creating", create_started_at=now())
        save()
        result = self.client.batches.create(
            model=batch["model"],
            src=cast("list[InlinedRequestDict]", payload),
            config={"display_name": batch["local_id"]},
        )
        batch.update(
            remote_id=result.name,
            status="accepted",
            accepted_at=now(),
            remote_status=str(getattr(result.state, "value", result.state)),
        )
        save()
        return result.model_dump(mode="json")

    def retrieve(self, remote_id: str) -> dict[str, Any]:
        return self.client.batches.get(name=remote_id).model_dump(mode="json")

    @staticmethod
    def results(remote: dict[str, Any]) -> list[dict[str, Any]]:
        records = (remote.get("dest") or {}).get("inlined_responses")
        if not isinstance(records, list):
            raise ValueError(
                "Terminal inline Batch has no inline results; review required"
            )
        return records


def require_batch_metadata(types: Any) -> None:
    if "metadata" not in getattr(types.InlinedResponse, "model_fields", {}):
        raise ValueError(
            "google-genai must support InlinedResponse.metadata before paid work"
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


def submit_prepared_batch(
    batch: dict[str, Any],
    output: Path,
    plan: dict[str, Any],
    state: dict[str, Any],
    transport: Transport,
    save,
    retry_policy: dict[str, Any] | None = None,
    budget_cap_usd: float = 30.0,
) -> dict[str, Any] | None:
    try:
        payload = read_json(output / batch["payload_file"])
        requests = read_json(output / batch["manifest_file"])
        validate_prepared_batch(batch, payload, requests, plan, state)
    except Exception as error:
        state["blocked"] = {
            "type": "prepared_payload_integrity_failed",
            "local_id": batch["local_id"],
            "details": safe_error(error),
            "at": now(),
        }
        save()
        return None
    timestamp = datetime.fromisoformat(now().replace("Z", "+00:00"))
    if batch.get("creation_retry_not_before") and timestamp < datetime.fromisoformat(
        batch["creation_retry_not_before"].replace("Z", "+00:00")
    ):
        return {"creation_retry_pending": True}
    attempts = batch.setdefault("creation_attempts", [])
    if len(attempts) >= 3:
        state["blocked"] = {
            "type": "creation_attempts_exhausted",
            "local_id": batch["local_id"],
            "at": now(),
        }
        save()
        return None
    if budget_exposure(state) > budget_cap_usd + 1e-9:
        state["blocked"] = {"type": "budget_invariant_breach", "at": now()}
        save()
        return None
    attempt = {
        "attempt_number": len(attempts) + 1,
        "started_at": now(),
        "status": "creating",
    }
    attempts.append(attempt)
    batch.update(status="creating", create_started_at=attempt["started_at"])
    save()
    try:
        remote = transport.create(batch, payload, save)
        attempt.update(
            status="accepted", remote_id=batch.get("remote_id"), completed_at=now()
        )
        batch.pop("creation_retry_not_before", None)
        save()
        atomic_write(output / "batches" / (batch["local_id"] + ".remote.json"), remote)
        return remote
    except Exception as error:
        code = safe_error(error)["http_status"]
        batch["status"] = (
            "rejected_for_review"
            if code in {400, 401, 403, 404, 429}
            else "creation_unknown"
        )
        diagnostics = creation_diagnostics(error)
        attempt.update(
            status="definitively_rejected"
            if batch["status"] == "rejected_for_review"
            else "creation_unknown",
            completed_at=now(),
            diagnostics=diagnostics,
        )
        if (
            code == 429
            and retry_policy
            and diagnostics["classification"]["retryable"]
            and len(attempts) < 3
        ):
            from api_retry_policy import retry_delay_seconds

            delay = max(
                retry_delay_seconds(retry_policy, len(attempts)),
                diagnostics.get("retry_after_seconds") or 0,
            )
            batch.update(
                status="prepared",
                creation_retry_not_before=(
                    datetime.fromisoformat(now().replace("Z", "+00:00"))
                    + timedelta(seconds=delay)
                ).isoformat(),
            )
            state["blocked"] = None
            save()
            return {"creation_retry_pending": True}
        state["blocked"] = {
            "type": "submission_failed_no_automatic_retry",
            "local_id": batch["local_id"],
            "details": diagnostics,
            "at": now(),
        }
        save()
        return None


def resolve_results(
    batch: dict[str, Any], records: list[dict[str, Any]], requests: list[dict[str, Any]]
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    expected = {record["item"]["custom_id"]: record["item"] for record in requests}
    actual = [(record.get("metadata") or {}).get("key") for record in records]
    if (
        len(expected) != len(requests)
        or len(actual) != len(set(actual))
        or set(actual) != set(expected)
        or set(batch["custom_ids"]) != set(expected)
    ):
        raise ValueError(
            "Gemini Batch result coverage does not match the submitted requests"
        )
    resolved = []
    for record in records:
        key = record["metadata"]["key"]
        body = copy.deepcopy(record.get("response") or {})
        if record.get("error"):
            body["error"] = {"present": True}
        resolved.append((expected[key], body))
    return resolved


def verify_seed_checkpoint(plan: dict[str, Any], state: dict[str, Any]) -> None:
    validate_state(plan, state)
    for rid, digest in plan["seed_row_digests"].items():
        saved = state["conversations"][rid]
        original = saved.get("original_row")
        if (
            not original
            or stable_digest(original, length=64) != digest
            or saved["conversation_log"] != original["conversation_log"]
            or saved.get("error")
        ):
            raise ValueError("Retained Gemini checkpoint rows changed")


def initial_validation_ids(plan: dict[str, Any], count: int) -> list[str]:
    chosen = []
    for role in plan["models"]:
        candidates = [
            condition["response_id"]
            for condition in plan["conditions"]
            if condition["model"] == role["model"]
            and condition["response_id"] not in plan["seed_row_digests"]
        ]
        if len(candidates) < count:
            raise ValueError("Not enough new formal conditions for the initial Batch")
        chosen.extend(candidates[:count])
    return chosen


def run(args: argparse.Namespace) -> int:
    config = read_json(args.config)
    plan = build_plan(config)
    cap = float(config["budget_usd"])
    if not math.isfinite(cap) or cap <= 0 or cap > 30:
        raise ValueError("The authorized new-work Gemini budget is at most US$30")
    retry_policy = None
    retry_binding = None
    if getattr(args, "retry_policy", None):
        from api_retry_policy import load_retry_policy

        retry_policy = load_retry_policy(args.retry_policy)
        retry_binding = {
            "policy_id": retry_policy["policy_id"],
            "policy_digest": retry_policy["policy_digest"],
            "source_sha256": sha256_file(args.retry_policy),
        }
    block_policy = None
    block_binding = None
    if getattr(args, "provider_block_policy", None):
        block_policy = load_provider_block_policy(args.provider_block_policy)
        block_binding = {
            "policy_id": block_policy["policy_id"],
            "policy_digest": block_policy["policy_digest"],
            "source_sha256": sha256_file(args.provider_block_policy),
        }
    if args.plan_only:
        print(
            json.dumps(
                {
                    **plan["expected_counts"],
                    "source_hashes": plan["source_hashes"],
                    "seed_source": plan["seed_source"],
                    "budget_cap_usd": cap,
                    "cost_basis": plan["pricing_basis"],
                    "paid_requests_submitted": 0,
                    "generation_only": True,
                    "execution_retry_policy": retry_binding,
                    "execution_provider_block_policy": block_binding,
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return 0
    output = args.output
    state_path = output / "state.json"
    if args.status:
        print(
            json.dumps(
                summarize(plan, read_json(state_path), cap)
                if state_path.exists()
                else {"started": False},
                sort_keys=True,
            )
        )
        return 0
    output.mkdir(parents=True, exist_ok=True)
    with (output / "runner.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        original_state_sha256 = sha256_file(state_path) if state_path.exists() else None
        state = read_json(state_path) if state_path.exists() else make_state(plan)
        verify_seed_checkpoint(plan, state)
        if retry_binding:
            if state.get("execution_retry_policy") not in (None, retry_binding):
                raise ValueError("The bound execution retry policy changed")
            state["execution_retry_policy"] = retry_binding
        if block_binding:
            if state.get("execution_provider_block_policy") not in (
                None,
                block_binding,
            ):
                raise ValueError("The bound execution provider-block policy changed")
            state["execution_provider_block_policy"] = block_binding
        state.setdefault(
            "initial_validation_ids",
            initial_validation_ids(
                plan, config["execution"]["first_submission_conditions_per_model"]
            ),
        )

        def save():
            atomic_write(state_path, state)
            atomic_write(output / "status.json", summarize(plan, state, cap))

        legacy_resume = getattr(args, "resume_rejected_429", None)
        final_resume = getattr(args, "resume_reviewed_429_once", None)
        if legacy_resume and final_resume:
            raise ValueError("Choose only one reviewed creation recovery")
        resume_id = final_resume or legacy_resume
        if resume_id:
            if retry_policy is None or original_state_sha256 is None:
                raise ValueError(
                    "Controlled HTTP429 resume requires the bound retry policy and existing state"
                )
            recovery = resume_reviewed_429_once if final_resume else resume_rejected_429
            recovery(
                plan,
                state,
                output,
                resume_id,
                cap,
                original_state_sha256,
                save,
            )
        atomic_write(output / "plan.json", plan)
        atomic_write(output / "config.json", config)
        save()
        if state.get("blocked"):
            if (
                retry_policy is None and block_policy is None
            ) or not automatic_recovery(
                plan, state, output, retry_policy, cap, save, block_policy
            ):
                print(
                    json.dumps(
                        {
                            "blocked": state["blocked"],
                            "retry_policy_stop_reason": state.get(
                                "retry_policy_stop_reason"
                            ),
                        }
                    ),
                    flush=True,
                )
                return 2
        transport = Transport()
        try:
            if not all(
                transport.model_available(role["model"]) for role in plan["models"]
            ):
                state["blocked"] = {"type": "configured_model_unavailable", "at": now()}
                save()
                return 2
        except Exception as error:
            state["blocked"] = {
                "type": "model_observation_failed",
                "details": safe_error(error),
                "at": now(),
            }
            save()
            return 2
        roles = {role["model"]: role for role in plan["models"]}
        while True:
            for identifier in [batch["local_id"] for batch in state["batches"]]:
                batch = next(
                    batch
                    for batch in state["batches"]
                    if batch["local_id"] == identifier
                )
                if batch["status"] in {
                    "creating",
                    "creation_unknown",
                    "accounting_unknown",
                }:
                    state["blocked"] = {
                        "type": "uncertain_batch_requires_review",
                        "local_id": batch["local_id"],
                        "at": now(),
                    }
                    save()
                    return 2
                if batch["status"] == "prepared":
                    if (
                        submit_prepared_batch(
                            batch,
                            output,
                            plan,
                            state,
                            transport,
                            save,
                            retry_policy,
                            cap,
                        )
                        is None
                    ):
                        return 2
                if batch["status"] != "accepted":
                    continue
                try:
                    remote = transport.retrieve(batch["remote_id"])
                except Exception as error:
                    state["last_poll_error"] = {
                        "details": safe_error(error),
                        "at": now(),
                    }
                    save()
                    continue
                batch.update(
                    remote_status=str(remote.get("state") or "unknown"),
                    last_polled_at=now(),
                )
                atomic_write(
                    output / "batches" / (batch["local_id"] + ".remote.json"), remote
                )
                save()
                if batch["remote_status"] not in TERMINAL:
                    continue
                try:
                    records = transport.results(remote)
                    atomic_write(
                        output / "batches" / (batch["local_id"] + ".results.json"),
                        records,
                    )
                    requests = read_json(output / batch["manifest_file"])
                    validate_prepared_batch(
                        batch,
                        read_json(output / batch["payload_file"]),
                        requests,
                        plan,
                        state,
                    )
                    resolved = resolve_results(batch, records, requests)
                    errors = []
                    unknown = False
                    transaction = copy.deepcopy(state)
                    for item, body in resolved:
                        body["_batch_end_time"] = remote.get("end_time")
                        result = apply_result(plan, transaction, item, body)
                        unknown = unknown or result["cost_usd"] is None
                        if not result["ok"]:
                            errors.append(result["error"])
                    transaction_batch = next(
                        b
                        for b in transaction["batches"]
                        if b["local_id"] == batch["local_id"]
                    )
                    transaction_batch.update(
                        status="accounting_unknown" if unknown else "completed",
                        applied_at=now(),
                        request_errors=len(errors),
                    )
                    state.clear()
                    state.update(transaction)
                    if errors:
                        state["blocked"] = {
                            "type": "paid_result_requires_review",
                            "error_count": len(errors),
                            "local_id": batch["local_id"],
                            "at": now(),
                        }
                    if not errors and budget_exposure(state) > cap + 1e-8:
                        state["blocked"] = {
                            "type": "budget_invariant_breach",
                            "at": now(),
                        }
                    save()
                    if state.get("blocked"):
                        if (
                            retry_policy is None and block_policy is None
                        ) or not automatic_recovery(
                            plan, state, output, retry_policy, cap, save, block_policy
                        ):
                            return 2
                    # No new submission is possible until the final accounting
                    # (including old unknown-fee holds) is within the same cap.
                    if budget_exposure(state) > cap + 1e-8:
                        state["blocked"] = {
                            "type": "budget_invariant_breach",
                            "at": now(),
                        }
                        save()
                        return 2
                except Exception as error:
                    state["blocked"] = {
                        "type": "result_validation_requires_review",
                        "local_id": batch["local_id"],
                        "details": safe_error(error),
                        "at": now(),
                    }
                    save()
                    return 2
            if not state.get("first_formal_batch_verified") and all(
                state["conversations"][rid].get("provider_block")
                or (
                    state["conversations"][rid]["next_turn"] >= 1
                    and not state["conversations"][rid].get("error")
                )
                for rid in state["initial_validation_ids"]
            ):
                state["first_formal_batch_verified"] = True
                save()
                print(
                    json.dumps(
                        {
                            "event": "first_formal_batch_verified",
                            "retained_formal_conditions": len(
                                state["initial_validation_ids"]
                            ),
                        }
                    ),
                    flush=True,
                )
            pending = pending_items(plan, state)
            previous_gate = copy.deepcopy(state.get("reviewed_recovery_gate"))
            permitted = recovery_candidates(state, pending)
            if previous_gate != state.get("reviewed_recovery_gate"):
                save()
            if not pending and not any(
                batch["status"] in ACTIVE for batch in state["batches"]
            ):
                summary = summarize(plan, state, cap)
                if (
                    not summary["terminal_coverage_complete"]
                    or summary["completed_assistant_calls"]
                    + summary["unanswered_assistant_turn_count"]
                    != sum(len(c["user_turns"]) for c in plan["conditions"])
                    or summary["errored_conversations"]
                ):
                    state["blocked"] = {
                        "type": "incomplete_final_coverage",
                        "at": now(),
                    }
                    save()
                    return 2
                verify_seed_checkpoint(plan, state)
                final = output / "gemini_targets.json"
                bundle = final_bundle(plan, state)
                bundle["metadata"].update(
                    creation_recovery_journal=copy.deepcopy(
                        state.get("creation_recovery_journal", [])
                    ),
                    creation_attempt_ledger=[
                        {
                            "local_id": batch["local_id"],
                            "request_sha256": batch["request_sha256"],
                            "attempts": copy.deepcopy(
                                batch.get("creation_attempts", [])
                            ),
                        }
                        for batch in state["batches"]
                        if batch.get("creation_attempts")
                    ],
                )
                atomic_write(final, bundle)
                atomic_write(
                    output / "completed.json",
                    {
                        "ok": True,
                        **summary,
                        "plan_digest": plan["plan_digest"],
                        "source_hashes": plan["source_hashes"],
                        "seed_source": plan["seed_source"],
                        "final_sha256": sha256_file(final),
                        "finished_at": now(),
                    },
                )
                print(
                    json.dumps(
                        {
                            "event": "generation_terminal_coverage_complete",
                            "complete_conversation_count": summary[
                                "complete_conversation_count"
                            ],
                            "provider_blocked_count": summary["provider_blocked_count"],
                            "cost_usd_at_reservation_rates": summary[
                                "cost_usd_at_reservation_rates"
                            ],
                            "estimated_charge_usd": summary["estimated_charge_usd"],
                        }
                    ),
                    flush=True,
                )
                return 0
            while (
                sum(batch["status"] in ACTIVE for batch in state["batches"])
                < config["execution"]["max_in_flight_batches"]
            ):
                busy = {
                    key
                    for batch in state["batches"]
                    if batch["status"] in ACTIVE
                    for key in batch["custom_ids"]
                }
                candidates = [
                    item for item in permitted if item["custom_id"] not in busy
                ]
                if not state.get("first_formal_batch_verified"):
                    candidates = [
                        item
                        for item in candidates
                        if item["response_id"] in state["initial_validation_ids"]
                        and item["turn_index"] == 0
                    ]
                if not candidates:
                    break
                model = candidates[0]["model"]
                role = roles[model]
                available = (
                    cap
                    - state["usage"]["gemini"]["cost_usd"]
                    - active_reservations(state)
                    - reviewed_unknown_cost_reservations(state)
                )
                chosen: list[dict[str, Any]] = []
                reservation = 0.0
                for item in [c for c in candidates if c["model"] == model][
                    : config["execution"]["max_batch_requests"]
                ]:
                    value = reservation_usd(item, role)
                    record = {"item": item, "body": request_body(item, role)}
                    if (
                        reservation + value > available
                        or len(
                            json_bytes([r["body"] for r in chosen] + [record["body"]])
                        )
                        > config["execution"]["inline_payload_max_bytes"]
                    ):
                        break
                    chosen.append(record)
                    reservation += value
                if not chosen:
                    if not any(batch["status"] in ACTIVE for batch in state["batches"]):
                        state["blocked"] = {"type": "budget_cap_reached", "at": now()}
                        save()
                        return 2
                    break
                payload = [record["body"] for record in chosen]
                digest = hashlib.sha256(
                    json_bytes({"model": model, "requests": payload})
                ).hexdigest()
                identifier = "conspire_gemini_" + digest[:24]
                recovery_review_id = None
                gate = state.get("reviewed_recovery_gate")
                if gate and gate.get("status") == "pending":
                    recovery_review_id = gate["review_id"]
                    identifier += "_r" + stable_digest(
                        {"review_id": recovery_review_id}, length=12
                    )
                if any(batch["local_id"] == identifier for batch in state["batches"]):
                    raise ValueError(
                        "Refusing to duplicate a previously prepared paid payload"
                    )
                batch = {
                    "local_id": identifier,
                    "model": model,
                    "status": "prepared",
                    "request_sha256": digest,
                    "payload_file": f"batches/{identifier}.payload.json",
                    "manifest_file": f"batches/{identifier}.manifest.json",
                    "custom_ids": [r["item"]["custom_id"] for r in chosen],
                    "request_count": len(chosen),
                    "reservation_usd": reservation,
                    "prepared_at": now(),
                }
                if recovery_review_id:
                    batch["authorized_recovery_review_id"] = recovery_review_id
                atomic_write(output / batch["payload_file"], payload)
                atomic_write(output / batch["manifest_file"], chosen)
                state["batches"].append(batch)
                save()
                if budget_exposure(state) > cap + 1e-8:
                    raise ValueError("Budget reservation exceeds authorized cap")
                if (
                    submit_prepared_batch(
                        batch, output, plan, state, transport, save, retry_policy, cap
                    )
                    is None
                ):
                    return 2
                print(
                    json.dumps(
                        {
                            "event": "batch_submitted"
                            if batch.get("status") == "accepted"
                            else "creation_retry_scheduled",
                            "model": model,
                            "remote_id": batch.get("remote_id"),
                            "requests": len(chosen),
                            "reservation_usd": round(reservation, 6),
                        }
                    ),
                    flush=True,
                )
            if args.advance_once:
                return 0
            time.sleep(
                recovery_wait_seconds(state, config["execution"]["poll_seconds"])
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--retry-policy",
        type=Path,
        help="Opt in to the separately authorized bounded execution retry policy",
    )
    parser.add_argument(
        "--provider-block-policy",
        type=Path,
        help="Quarantine documented no-text OTHER outcomes without replaying them",
    )
    creation_recovery = parser.add_mutually_exclusive_group()
    creation_recovery.add_argument(
        "--resume-rejected-429",
        metavar="LOCAL_ID",
        help="One reviewed diagnostic retry of a definitive legacy HTTP429 rejection",
    )
    creation_recovery.add_argument(
        "--resume-reviewed-429-once",
        metavar="LOCAL_ID",
        help="After new user consent, allow the final third creation attempt with both prior rejections retained",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--plan-only", action="store_true")
    group.add_argument("--status", action="store_true")
    group.add_argument("--advance-once", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(
            json.dumps({"event": "runner_failed", "details": safe_error(error)}),
            flush=True,
        )
        raise SystemExit(2) from None
