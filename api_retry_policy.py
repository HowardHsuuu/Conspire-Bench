"""Bounded retries for explicit API failures, independent of scientific inputs.

A retryable decision does not prove that a Batch-creation POST was rejected.
Callers must reconcile uncertain submissions rather than create another job.
No error text, request content, credentials, or network calls are emitted here.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

DEFAULT_POLICY = Path(__file__).resolve().parent / "configs/api_retry_policy_v1.json"
AUTHORIZED_CAPS = {"openai": 20.0, "anthropic": 22.0, "gemini": 30.0}
TRANSIENT_HTTP = {408, 500, 502, 503, 504, 529}
GEMINI_TRANSIENT_CODES = {4, 13, 14}
PERMANENT_HINTS = (
    "billing",
    "spend cap",
    "spending cap",
    "spend_limit",
    "spending_limit",
    "credit_balance",
    "monthly",
    "daily",
    "permonth",
    "per_month",
    "per month",
    "perday",
    "daily quota",
    "per day",
    "per_day",
    "per-day",
    "insufficient_quota",
    "insufficient quota",
    "insufficient credit",
    "insufficient balance",
    "quota exhausted",
    "exhausted quota",
    "credit balance",
    "payment",
    "prepay",
    "unpaid",
    "api key",
    "api_key",
    "authentication",
    "unauthorized",
    "permission",
    "invalid argument",
    "context length",
    "maximum context",
    "safety",
    "recitation",
    "prohibited",
    "blocked prompt",
    "content filter",
)
RATE_HINTS = (
    "rate limit",
    "rate_limit",
    "too many requests",
    "per minute",
    "per_minute",
    "perminute",
    "per second",
    "per_second",
    "persecond",
    "retry after",
    "tokensperminute",
    "requestsperminute",
    " tpm",
    " rpm",
)


def load_retry_policy(path: str | Path = DEFAULT_POLICY) -> dict[str, Any]:
    policy = json.loads(Path(path).read_text(encoding="utf-8"))
    attempts = policy.get("max_total_attempts")
    if (
        isinstance(attempts, bool)
        or not isinstance(attempts, int)
        or not 1 <= attempts <= 3
    ):
        raise ValueError("Retry policy permits at most three total attempts")
    delays = policy.get("retry_delays_seconds")
    if (
        not isinstance(delays, list)
        or len(delays) != attempts - 1
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 1 <= value <= 3600
            for value in delays
        )
    ):
        raise ValueError("Retry policy requires bounded positive backoff delays")
    if policy.get("budget_caps_usd") != AUTHORIZED_CAPS:
        raise ValueError("Retry policy must preserve the authorized provider caps")
    required = {
        "retry_only_explicit_failed_requests": True,
        "never_replay_successful": True,
        "reconcile_uncertain_submissions": True,
        "retry_refusals_or_truncation": False,
    }
    if any(policy.get(key) is not value for key, value in required.items()):
        raise ValueError("Retry policy may not weaken successful/uncertain-data guards")
    if policy.get("schema_version") != "1.0" or not isinstance(
        policy.get("policy_id"), str
    ):
        raise ValueError("Invalid retry policy identity")
    policy.pop("policy_digest", None)
    encoded = json.dumps(
        policy, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return {**policy, "policy_digest": hashlib.sha256(encoded.encode()).hexdigest()}


def can_retry(policy: Mapping[str, Any], physical_attempts: int) -> bool:
    if (
        isinstance(physical_attempts, bool)
        or not isinstance(physical_attempts, int)
        or physical_attempts < 1
    ):
        raise ValueError(
            "A failed logical request must have a recorded physical attempt"
        )
    return physical_attempts < int(policy["max_total_attempts"])


def retry_delay_seconds(policy: Mapping[str, Any], physical_attempts: int) -> float:
    if not can_retry(policy, physical_attempts):
        raise ValueError("The logical request has exhausted its retry budget")
    return float(policy["retry_delays_seconds"][physical_attempts - 1])


def _quota_fields(value: Any, depth: int = 0) -> str:
    """Inspect structured quota identifiers internally, never echoing provider text."""
    if depth > 8:
        return ""
    parts: list[str] = []
    if isinstance(value, Mapping):
        for key, nested in value.items():
            if key in {
                "quotaMetric",
                "quota_metric",
                "quotaId",
                "quota_id",
                "quotaUnit",
                "quota_unit",
                "description",
            } and isinstance(nested, str):
                parts.append(nested)
                if key in {"quotaUnit", "quota_unit"}:
                    lowered = nested.lower()
                    if "/min" in lowered:
                        parts.append("per minute")
                    elif "/d/" in lowered or "/day" in lowered:
                        parts.append("per day")
                    elif "/s/" in lowered or "/sec" in lowered:
                        parts.append("per second")
            elif isinstance(nested, (Mapping, list)):
                parts.append(_quota_fields(nested, depth + 1))
    elif isinstance(value, list):
        parts.extend(_quota_fields(item, depth + 1) for item in value)
    return " ".join(parts).lower()


def _fields(error: Any) -> tuple[str | int | None, str]:
    """Inspect error fields without returning their potentially sensitive text."""
    codes: list[str | int] = []
    messages: list[str] = []
    selected: str | int | None = None
    value = error
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            return None, value.lower()
    for _ in range(5):
        if not isinstance(value, Mapping):
            break
        level_codes: list[str | int] = []
        for name in ("code", "type", "status"):
            candidate = value.get(name)
            if (
                isinstance(candidate, (str, int))
                and not isinstance(candidate, bool)
                and candidate not in {"error", ""}
            ):
                codes.append(candidate)
                level_codes.append(candidate)
        if level_codes:
            selected = level_codes[0]
        if isinstance(value.get("message"), str):
            messages.append(value["message"])
        messages.append(_quota_fields(value.get("details")))
        nested = value.get("error")
        if isinstance(nested, str):
            messages.append(nested)
        if not isinstance(nested, Mapping):
            break
        value = nested
    return selected, " ".join([*(str(item) for item in codes), *messages]).lower()


def classify_transient(
    provider: str,
    error: Any,
    status_code: int | None = None,
    *,
    response_present: bool = False,
) -> dict[str, Any]:
    code, description = _fields(error)
    status = (
        status_code
        if isinstance(status_code, int) and not isinstance(status_code, bool)
        else None
    )
    if provider == "gemini" and status == 429:
        quota = _quota_fields(error)
        if any(term in quota for term in RATE_HINTS):
            # Google's generic quota boilerplate mentions billing even for an
            # explicit per-minute quota. Preserve real billing/cap failures.
            description = description.replace("check your plan and billing details", "")

    def decision(eligible: bool, reason: str) -> dict[str, Any]:
        known_codes = {
            "server_error",
            "internal_error",
            "service_unavailable",
            "rate_limit_exceeded",
            "rate_limit_error",
            "overloaded_error",
            "api_error",
            "insufficient_quota",
            "invalid_request_error",
            "authentication_error",
            "permission_error",
            "not_found_error",
            "unavailable",
            "internal",
            "deadline_exceeded",
            "resource_exhausted",
            "unauthenticated",
            "permission_denied",
        }
        safe_code = (
            code if isinstance(code, int) or str(code).lower() in known_codes else None
        )
        return {
            "retryable": eligible,
            "reason": reason,
            "error_code": safe_code,
            "status_code": status,
        }

    if response_present:
        return decision(False, "response_already_returned")
    if not error and status not in TRANSIENT_HTTP:
        return decision(False, "no_explicit_failure")
    if any(term in description for term in PERMANENT_HINTS):
        return decision(False, "nontransient_account_or_request_failure")
    if status in {400, 401, 402, 403, 404, 409, 422}:
        return decision(False, "nontransient_http_status")
    if provider == "gemini" and status is None:
        rpc_code = {"UNAVAILABLE": 14, "INTERNAL": 13, "DEADLINE_EXCEEDED": 4}.get(
            str(code).upper(), code
        )
        return decision(
            rpc_code in GEMINI_TRANSIENT_CODES,
            "explicit_transient_rpc"
            if rpc_code in GEMINI_TRANSIENT_CODES
            else "nontransient_or_unclassified_rpc",
        )
    if status in TRANSIENT_HTTP:
        return decision(True, "explicit_transient_http")
    normalized = str(code or "").lower()
    if provider == "anthropic" and normalized in {"overloaded_error", "api_error"}:
        return decision(True, "explicit_transient_anthropic_error")
    if provider == "openai" and normalized in {
        "server_error",
        "internal_error",
        "service_unavailable",
    }:
        return decision(True, "explicit_transient_openai_error")
    rate_limited = status == 429 or normalized in {
        "rate_limit_exceeded",
        "rate_limit_error",
    }
    if rate_limited and any(term in description for term in RATE_HINTS):
        return decision(True, "explicit_rate_limit")
    return decision(False, "nontransient_or_unclassified_failure")


def classify_batch_record(provider: str, record: Mapping[str, Any]) -> dict[str, Any]:
    if provider == "gemini":
        return classify_transient(
            provider, record.get("error"), response_present=bool(record.get("response"))
        )
    if provider == "openai":
        response = record.get("response") or {}
        body = response.get("body") or {}
        has_output = (
            bool(body.get("output") or body.get("choices"))
            or body.get("status") in {"completed", "incomplete"}
            or bool(body.get("incomplete_details"))
        )
        return classify_transient(
            provider,
            record.get("error") or body.get("error"),
            response.get("status_code"),
            response_present=has_output,
        )
    if provider == "anthropic":
        result = record.get("result") or {}
        return classify_transient(
            provider,
            result.get("error"),
            response_present=result.get("type") != "errored",
        )
    raise ValueError("Unsupported Batch retry provider")


def classify_exception(provider: str, error: BaseException) -> dict[str, Any]:
    headers = getattr(getattr(error, "response", None), "headers", None)
    if (
        headers is not None
        and str(headers.get("x-should-retry", "")).lower() == "false"
    ):
        return {
            "retryable": False,
            "reason": "provider_explicitly_disallows_retry",
            "error_code": None,
            "status_code": getattr(error, "status_code", None),
        }
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(error, "status", None)
    if provider == "gemini" and (
        not isinstance(status, int) or isinstance(status, bool)
    ):
        status = getattr(error, "code", None)
    body = getattr(error, "body", None)
    if body is None:
        body = getattr(error, "response_json", None)
    if body is None and provider == "gemini":
        body = getattr(error, "details", None)
    if body is None:
        body = {"message": getattr(error, "message", "")}
    if not isinstance(status, int) or isinstance(status, bool):
        return {
            "retryable": False,
            "reason": "ambiguous_transport_or_local_failure",
            "error_code": None,
            "status_code": None,
        }
    return classify_transient(provider, body or {"code": status}, status)
