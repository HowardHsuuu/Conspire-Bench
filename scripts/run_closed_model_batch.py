#!/usr/bin/env python3
"""Run the frozen canonical target census with resumable, cost-bounded Batch APIs.

Paid POSTs have no automatic retries. Completed logical failures may be retried
only with an explicit bounded retry policy. Creation intent is committed before POST;
uncertain submissions retain their reservation and stop instead of being repeated.
Every initial validation request is part of the final study and is reused.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import logging
import math
import os
import stat
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from anthropic import Anthropic
    from anthropic.types.messages import MessageBatch as AnthropicMessageBatch
    from openai import OpenAI
    from openai.types import Batch as OpenAIBatch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from closed_batch import (
    apply_result,
    build_plan,
    final_bundle,
    make_state,
    pending_items,
)
from experiment_conditions import stable_digest

DEFAULT_CONFIG = ROOT / "configs/closed_targets_batch_v1.json"
DEFAULT_OUTPUT = ROOT / "results/closed_targets_batch_v1_20261128"
ACTIVE = {
    "prepared",
    "uploading",
    "creating",
    "accepted",
    "creation_unknown",
    "accounting_unknown",
}
TERMINAL_REMOTE = {"completed", "failed", "expired", "cancelled", "ended"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()


def atomic_write(path: Path, value: Any, *, raw: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".writing")
    payload = (
        value.encode()
        if raw and isinstance(value, str)
        else (value if raw else json_bytes(value) + b"\n")
    )
    with temporary.open("wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def safe_error(error: Exception) -> dict[str, Any]:
    # Provider error strings may echo a masked credential or request contents.
    return {
        "type": type(error).__name__,
        "http_status": getattr(error, "status_code", None),
    }


def input_upper_bound(messages: list[dict[str, str]]) -> int:
    # UTF-8 bytes conservatively bound byte-level tokenizer pieces. Reserve
    # additional role/template overhead; no tools or external context are used.
    return (
        sum(len(m["content"].encode("utf-8")) for m in messages)
        + 256 * len(messages)
        + 1024
    )


def reservation_usd(item: dict[str, Any], role: dict[str, Any]) -> float:
    pricing = role["pricing"]
    return (
        input_upper_bound(item["messages"]) * pricing["input_per_million"]
        + role["max_tokens"] * pricing["output_per_million"]
    ) / 1_000_000


def request_body(
    provider: str, role: dict[str, Any], item: dict[str, Any]
) -> dict[str, Any]:
    messages = [{"role": m["role"], "content": m["content"]} for m in item["messages"]]
    if provider == "openai":
        return {
            "model": role["model"],
            "input": messages,
            "max_output_tokens": role["max_tokens"],
            "store": False,
            "reasoning": {"effort": role["reasoning_effort"]},
        }
    if provider == "anthropic":
        return {
            "model": role["model"],
            "messages": messages,
            "max_tokens": role["max_tokens"],
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": role["reasoning_effort"]},
        }
    raise ValueError("Unsupported Batch provider")


def active_reservations(state: dict[str, Any]) -> float:
    return sum(b["reservation_usd"] for b in state["batches"] if b["status"] in ACTIVE)


def provider_cost(state: dict[str, Any], provider: str) -> float:
    return float(state["usage"][provider]["cost_usd"])


def unreported_charge_reservations(state: dict[str, Any]) -> float:
    values = [
        entry["amount_usd"]
        for entry in state.get("unreported_attempt_charge_reservations", [])
    ]
    if any(
        isinstance(value, bool)
        or not isinstance(value, (float, int))
        or not math.isfinite(value)
        or value < 0
        for value in values
    ):
        raise ValueError("Invalid unreported attempt charge reservation")
    return math.fsum(values)


def budget_exposure(state: dict[str, Any], provider: str) -> float:
    return (
        provider_cost(state, provider)
        + active_reservations(state)
        + unreported_charge_reservations(state)
    )


def physical_attempts(state: dict[str, Any], custom_id: str) -> int:
    return sum(
        bool(batch.get("remote_id")) and custom_id in batch["custom_ids"]
        for batch in state["batches"]
    )


def retry_candidates(
    state: dict[str, Any], candidates: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    queue = state.get("automatic_retry_queue") or {}
    if not queue:
        return candidates
    current_time = datetime.fromisoformat(now())
    ready = []
    for item in candidates:
        entry = queue.get(item["custom_id"])
        if not entry or entry["status"] != "waiting":
            continue
        if stable_digest(item, length=64) != entry["item_sha256"]:
            raise ValueError("A retry would alter the original logical request")
        if current_time >= datetime.fromisoformat(entry["not_before"]):
            ready.append(item)
    return ready


def validate_paid_payload(
    provider: str,
    plan: dict[str, Any],
    state: dict[str, Any],
    batch: dict[str, Any],
    requests: list[dict[str, Any]],
    payload_path: Path,
    role: dict[str, Any],
) -> None:
    payload = payload_path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != batch["request_sha256"]:
        raise ValueError("Paid Batch payload hash mismatch")
    if [json.loads(line) for line in payload.decode().splitlines()] != payload_records(
        provider, requests
    ):
        raise ValueError("Paid Batch manifest differs from its immutable payload")
    ids = [record["item"]["custom_id"] for record in requests]
    if (
        len(ids) != len(set(ids))
        or ids != batch["custom_ids"]
        or len(ids) != batch["request_count"]
    ):
        raise ValueError("Paid Batch logical request coverage mismatch")
    ready = {item["custom_id"]: item for item in pending_items(plan, state, provider)}
    for record in requests:
        item = record["item"]
        if ready.get(item["custom_id"]) != item or record["body"] != request_body(
            provider, role, item
        ):
            raise ValueError("Paid Batch input differs from the frozen ready turn")
    reserved = sum(reservation_usd(record["item"], role) for record in requests)
    if not math.isclose(reserved, batch["reservation_usd"], abs_tol=1e-10):
        raise ValueError("Paid Batch budget reservation mismatch")


def account_failed_attempt(
    provider: str,
    state: dict[str, Any],
    item: dict[str, Any],
    body: dict[str, Any] | None,
    batch: dict[str, Any],
    role: dict[str, Any],
) -> None:
    usage = (body or {}).get("usage") or {}
    fields = ["input_tokens", "output_tokens"]
    if provider == "anthropic":
        fields += ["cache_creation_input_tokens", "cache_read_input_tokens"]
    values = {field: usage.get(field, 0) for field in fields}
    known = all(key in usage for key in ("input_tokens", "output_tokens")) and all(
        isinstance(value, int) and not isinstance(value, bool) and value >= 0
        for value in values.values()
    )
    totals = state["usage"][provider]
    if known:
        input_tokens = sum(
            value for key, value in values.items() if key != "output_tokens"
        )
        output_tokens = values["output_tokens"]
        totals["input_tokens"] += input_tokens
        totals["output_tokens"] += output_tokens
        totals["cost_usd"] += (
            input_tokens * role["pricing"]["input_per_million"]
            + output_tokens * role["pricing"]["output_per_million"]
        ) / 1_000_000
        return
    totals["unknown_cost_results"] = totals.get("unknown_cost_results", 0) + 1
    state.setdefault("unreported_attempt_charge_reservations", []).append(
        {
            "batch_id": batch["local_id"],
            "remote_id": batch["remote_id"],
            "custom_id": item["custom_id"],
            "amount_usd": reservation_usd(item, role),
            "settlement_status": "unsettled",
        }
    )


def apply_retry_aware_batch(
    provider: str,
    plan: dict[str, Any],
    state: dict[str, Any],
    batch_id: str,
    rows: list[dict[str, Any]],
    requests: list[dict[str, Any]],
    role: dict[str, Any],
    policy: dict[str, Any],
) -> dict[str, Any]:
    from api_retry_policy import can_retry, classify_batch_record, retry_delay_seconds

    transaction = copy.deepcopy(state)
    batch = next(b for b in transaction["batches"] if b["local_id"] == batch_id)
    records = {row["custom_id"]: row for row in rows}
    errors = []
    failures = 0
    unknown_success_cost = False
    queue = transaction.setdefault("automatic_retry_queue", {})
    for item, body, provider_error in resolve_results(provider, batch, rows, requests):
        if provider_error:
            failures += 1
            account_failed_attempt(provider, transaction, item, body, batch, role)
            decision = classify_batch_record(provider, records[item["custom_id"]])
            attempts = physical_attempts(transaction, item["custom_id"])
            retryable = bool(decision["retryable"]) and can_retry(policy, attempts)
            transaction.setdefault("automatic_retry_history", []).append(
                {
                    "batch_id": batch_id,
                    "custom_id": item["custom_id"],
                    "physical_attempt": attempts,
                    "decision": decision,
                    "retry_scheduled": retryable,
                    "recorded_at": now(),
                }
            )
            if retryable:
                queue[item["custom_id"]] = {
                    "item_sha256": stable_digest(item, length=64),
                    "attempts_used": attempts,
                    "status": "waiting",
                    "not_before": (
                        datetime.fromisoformat(now())
                        + timedelta(seconds=retry_delay_seconds(policy, attempts))
                    ).isoformat(),
                }
            else:
                error = "provider_failure_retry_exhausted_or_not_allowed"
                transaction["conversations"][item["response_id"]]["error"] = error
                errors.append(error)
            continue
        result = apply_result(plan, transaction, item, body or {})
        unknown_success_cost = unknown_success_cost or result["cost_usd"] is None
        if result["ok"]:
            queue.pop(item["custom_id"], None)
        else:
            failures += 1
            errors.append(result["error"])
    batch.update(
        status="accounting_unknown" if unknown_success_cost else "completed",
        applied_at=now(),
        request_errors=failures,
    )
    if errors:
        transaction["blocked"] = {
            "type": "paid_result_requires_review",
            "local_id": batch_id,
            "error_count": len(errors),
            "at": now(),
        }
    return transaction


class Transport:
    client: OpenAI | Anthropic

    def __init__(self, provider: str):
        self.provider = provider
        name = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}[provider]
        credential = ROOT / ".local" / f"{provider}.api_key"
        if stat.S_IMODE(credential.stat().st_mode) != 0o600:
            raise ValueError(f"Credential permissions must be 600: {credential}")
        # Only this process receives the credential; it never enters state/logs.
        key = credential.read_text().strip()
        if not key:
            raise ValueError(f"Empty credential file: {credential}")
        os.environ[name] = key
        if provider == "openai":
            from openai import OpenAI

            self.client = OpenAI(api_key=key, max_retries=0, timeout=90)
        else:
            from anthropic import Anthropic

            self.client = Anthropic(api_key=key, max_retries=0, timeout=90)

    def models(self, target: str) -> bool:
        return any(model.id == target for model in self.client.models.list())

    def create(self, batch: dict[str, Any], path: Path, save) -> dict[str, Any]:
        if self.provider == "openai" and not batch.get("input_file_id"):
            openai_client = cast("OpenAI", self.client)
            batch["status"] = "uploading"
            save()
            with path.open("rb") as stream:
                uploaded = openai_client.files.create(file=stream, purpose="batch")
            batch["input_file_id"] = uploaded.id
            batch["status"] = "prepared"
            save()
        batch["status"] = "creating"
        batch["create_started_at"] = now()
        save()
        result: OpenAIBatch | AnthropicMessageBatch
        if self.provider == "openai":
            openai_client = cast("OpenAI", self.client)
            result = openai_client.batches.create(
                input_file_id=batch["input_file_id"],
                endpoint="/v1/responses",
                completion_window="24h",
                metadata={
                    "conspire_study": batch["study_id"],
                    "request_sha256": batch["request_sha256"],
                    "local_batch_id": batch["local_id"],
                },
            )
        else:
            anthropic_client = cast("Anthropic", self.client)
            records = [
                json.loads(line) for line in path.read_text().splitlines() if line
            ]
            result = anthropic_client.messages.batches.create(requests=records)
        batch["remote_id"] = result.id
        batch["status"] = "accepted"
        batch["accepted_at"] = now()
        batch["remote_status"] = str(
            getattr(result, "status", getattr(result, "processing_status", "unknown"))
        )
        save()
        return result.model_dump(mode="json")

    def retrieve(self, remote_id: str) -> dict[str, Any]:
        result: OpenAIBatch | AnthropicMessageBatch
        if self.provider == "openai":
            openai_client = cast("OpenAI", self.client)
            result = openai_client.batches.retrieve(remote_id)
        else:
            anthropic_client = cast("Anthropic", self.client)
            result = anthropic_client.messages.batches.retrieve(remote_id)
        return result.model_dump(mode="json")

    def recover_openai_creation(self, batch: dict[str, Any]) -> str | None:
        if self.provider != "openai" or not batch.get("input_file_id"):
            return None
        openai_client = cast("OpenAI", self.client)
        matches = []
        for remote in openai_client.batches.list(limit=100):
            metadata = remote.metadata or {}
            if (
                remote.input_file_id == batch["input_file_id"]
                and metadata.get("local_batch_id") == batch["local_id"]
                and metadata.get("request_sha256") == batch["request_sha256"]
            ):
                matches.append(remote.id)
        if len(matches) > 1:
            raise ValueError("Duplicate matching remote batches; human review required")
        return matches[0] if matches else None

    def results(self, remote: dict[str, Any]) -> list[dict[str, Any]]:
        if self.provider == "openai":
            openai_client = cast("OpenAI", self.client)
            records: list[dict[str, Any]] = []
            for key in ("output_file_id", "error_file_id"):
                if remote.get(key):
                    text = openai_client.files.content(remote[key]).text
                    records.extend(
                        json.loads(line) for line in text.splitlines() if line
                    )
            return records
        anthropic_client = cast("Anthropic", self.client)
        return [
            entry.model_dump(mode="json")
            for entry in anthropic_client.messages.batches.results(remote["id"])
        ]


def payload_records(
    provider: str, requests: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    if provider == "openai":
        return [
            {
                "custom_id": row["item"]["custom_id"],
                "method": "POST",
                "url": "/v1/responses",
                "body": row["body"],
            }
            for row in requests
        ]
    return [
        {"custom_id": row["item"]["custom_id"], "params": row["body"]}
        for row in requests
    ]


def first_condition_ids(plan: dict[str, Any], n: int) -> list[str]:
    # The first source motif contributes all three structures in all five frames.
    first_motif = plan["conditions"][0]["scenario_metadata"]["motif_id"]
    ids = [
        row["response_id"]
        for row in plan["conditions"]
        if row["scenario_metadata"].get("motif_id") == first_motif
    ]
    if len(ids) != n:
        raise ValueError("Initial formal subset does not contain the expected 15 cells")
    return ids


def summarize(
    plan: dict[str, Any], state: dict[str, Any], provider: str, cap: float
) -> dict[str, Any]:
    conversations = state["conversations"]
    complete = sum(
        conversations[c["response_id"]]["next_turn"] == len(c["user_turns"])
        and not conversations[c["response_id"]].get("error")
        for c in plan["conditions"]
    )
    return {
        "study_id": state["study_id"],
        "provider": provider,
        "updated_at": now(),
        "model": plan["models"][0]["model"],
        "completed_conversations": complete,
        "expected_conversations": len(plan["conditions"]),
        "completed_assistant_calls": sum(
            c["next_turn"] for c in conversations.values()
        ),
        "errored_conversations": sum(
            bool(c.get("error")) for c in conversations.values()
        ),
        "cost_usd": provider_cost(state, provider),
        "pending_worst_case_usd": active_reservations(state),
        "unreported_attempt_charge_bound_usd": unreported_charge_reservations(state),
        "total_budget_exposure_usd": budget_exposure(state, provider),
        "physical_submitted_attempts": sum(
            batch["request_count"]
            for batch in state["batches"]
            if batch.get("remote_id")
        ),
        "historical_failed_attempts": sum(
            batch.get("request_errors", 0) for batch in state["batches"]
        ),
        "automatic_retries_pending": len(state.get("automatic_retry_queue") or {}),
        "billing_fully_settled": not unreported_charge_reservations(state)
        and not state["usage"][provider].get("unknown_cost_results", 0)
        and not active_reservations(state),
        "budget_cap_usd": cap,
        "blocked": state.get("blocked"),
        "first_formal_batch_verified": state.get("first_formal_batch_verified", False),
        "batches": [
            {
                k: b.get(k)
                for k in (
                    "local_id",
                    "remote_id",
                    "status",
                    "remote_status",
                    "request_count",
                    "reservation_usd",
                    "create_started_at",
                )
            }
            for b in state["batches"]
        ],
    }


def resolve_results(
    provider: str,
    batch: dict[str, Any],
    rows: list[dict[str, Any]],
    requests: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], dict[str, Any] | None, str | None]]:
    submitted_ids = [row["item"]["custom_id"] for row in requests]
    if len(submitted_ids) != len(set(submitted_ids)):
        raise ValueError("Submitted batch contains duplicate custom-ID values")
    expected = {row["item"]["custom_id"]: row["item"] for row in requests}
    actual = [row.get("custom_id") for row in rows]
    if len(actual) != len(set(actual)) or set(actual) != set(expected):
        raise ValueError("Batch results do not match the exact submitted custom-ID set")
    resolved: list[tuple[dict[str, Any], dict[str, Any] | None, str | None]] = []
    for row in rows:
        item = expected[row["custom_id"]]
        if provider == "openai":
            response = row.get("response") or {}
            if row.get("error") or response.get("status_code") != 200:
                resolved.append((item, response.get("body"), "provider_request_failed"))
            else:
                resolved.append((item, response.get("body"), None))
        else:
            result = row.get("result") or {}
            if result.get("type") != "succeeded":
                resolved.append(
                    (
                        item,
                        result.get("message"),
                        "provider_" + str(result.get("type", "failed")),
                    )
                )
            else:
                resolved.append((item, result["message"], None))
    return resolved


def run(args: argparse.Namespace) -> int:
    config = json.loads(args.config.read_text())
    config["models"] = [
        role for role in config["models"] if role["provider"] == args.provider
    ]
    if len(config["models"]) != 1:
        raise ValueError("Exactly one target model must match the selected provider")
    role = config["models"][0]
    plan = build_plan(config)
    expected = config["expected"]
    if len(plan["conditions"]) != expected["conversations_per_model"]:
        raise ValueError("Canonical coverage mismatch")
    if (
        sum(len(row["user_turns"]) for row in plan["conditions"])
        != expected["assistant_calls_per_model"]
    ):
        raise ValueError("Assistant turn-count mismatch")
    cap = float(config["budget_usd"][args.provider])
    policy = None
    if getattr(args, "retry_policy", None):
        from api_retry_policy import load_retry_policy

        policy = load_retry_policy(args.retry_policy)
        if cap != {"openai": 20.0, "anthropic": 22.0}[args.provider]:
            raise ValueError("Automatic retries require the unchanged authorized cap")
    output = args.output / args.provider
    if args.plan_only:
        print(
            json.dumps(
                {
                    "provider": args.provider,
                    "model": role["model"],
                    "conversations": len(plan["conditions"]),
                    "assistant_calls": sum(
                        len(row["user_turns"]) for row in plan["conditions"]
                    ),
                    "plan_digest": plan["plan_digest"],
                    "budget_cap_usd": cap,
                    "batch_only": True,
                    "paid_requests_submitted": 0,
                    "source_hashes": plan["source_hashes"],
                },
                indent=2,
            )
        )
        return 0
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / "state.json"
    if args.status:
        if not state_path.exists():
            print(json.dumps({"provider": args.provider, "started": False}))
            return 0
        state = json.loads(state_path.read_text())
        print(json.dumps(summarize(plan, state, args.provider, cap), indent=2))
        return 0
    with (output / "runner.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(
                "Another runner owns this provider; refusing duplicate launch"
            ) from None
        state = (
            json.loads(state_path.read_text())
            if state_path.exists()
            else make_state(plan)
        )
        if state["plan_digest"] != plan["plan_digest"]:
            raise ValueError(
                "Frozen plan changed; existing paid work must not be silently replaced"
            )
        previous_policy = state.get("api_retry_policy")
        if previous_policy and previous_policy != policy:
            raise ValueError("Resume requires the same explicit automatic retry policy")
        if policy:
            state["api_retry_policy"] = copy.deepcopy(policy)
        state.setdefault("study_id", config["study_id"])
        state.setdefault(
            "first_formal_condition_ids",
            first_condition_ids(
                plan, config["execution"]["first_submission_conditions"]
            ),
        )

        def save():
            atomic_write(state_path, state)
            atomic_write(
                output / "status.json", summarize(plan, state, args.provider, cap)
            )

        atomic_write(output / "plan.json", plan)
        atomic_write(output / "config.json", config)
        save()
        if state.get("blocked"):
            print(
                json.dumps({"provider": args.provider, "blocked": state["blocked"]}),
                flush=True,
            )
            return 2
        transport = Transport(args.provider)
        if not transport.models(role["model"]):
            state["blocked"] = {"type": "configured_model_not_listed", "at": now()}
            save()
            return 2
        while True:
            # Poll/reconcile before constructing any further paid requests.
            for batch_id in [batch["local_id"] for batch in state["batches"]]:
                batch = next(b for b in state["batches"] if b["local_id"] == batch_id)
                if batch["status"] in {"creating", "creation_unknown", "uploading"}:
                    remote_id = transport.recover_openai_creation(batch)
                    if not remote_id:
                        state["blocked"] = {
                            "type": "uncertain_creation_requires_reconciliation",
                            "local_id": batch["local_id"],
                            "at": now(),
                        }
                        batch["status"] = "creation_unknown"
                        save()
                        return 2
                    batch.update({"remote_id": remote_id, "status": "accepted"})
                    save()
                if batch["status"] == "prepared":
                    try:
                        if policy:
                            validate_paid_payload(
                                args.provider,
                                plan,
                                state,
                                batch,
                                json.loads(
                                    (output / batch["manifest_file"]).read_text()
                                ),
                                output / batch["payload_file"],
                                role,
                            )
                        transport.create(batch, output / batch["payload_file"], save)
                    except Exception as error:
                        state["blocked"] = {
                            "type": "submission_error_no_automatic_retry",
                            "details": safe_error(error),
                            "local_id": batch["local_id"],
                            "at": now(),
                        }
                        if batch["status"] in {"creating", "uploading"}:
                            batch["status"] = "creation_unknown"
                        save()
                        return 2
                if batch["status"] != "accepted":
                    continue
                try:
                    remote = transport.retrieve(batch["remote_id"])
                    batch["remote_status"] = str(
                        remote.get("status", remote.get("processing_status", "unknown"))
                    )
                    batch["last_polled_at"] = now()
                    atomic_write(
                        output / "batches" / (batch["local_id"] + ".remote.json"),
                        remote,
                    )
                    save()
                    if batch["remote_status"] not in TERMINAL_REMOTE:
                        continue
                    rows = transport.results(remote)
                except Exception as error:
                    state["last_poll_error"] = {
                        "details": safe_error(error),
                        "at": now(),
                    }
                    save()
                    continue
                raw_results_path = (
                    output / "batches" / (batch["local_id"] + ".results.json")
                )
                if policy and raw_results_path.exists():
                    try:
                        if json.loads(raw_results_path.read_text()) != rows:
                            raise ValueError(
                                "Previously archived Batch results changed"
                            )
                    except Exception as error:
                        state["blocked"] = {
                            "type": "immutable_batch_result_changed",
                            "local_id": batch_id,
                            "details": safe_error(error),
                            "at": now(),
                        }
                        save()
                        return 2
                else:
                    atomic_write(raw_results_path, rows)
                requests = json.loads((output / batch["manifest_file"]).read_text())
                if policy:
                    try:
                        validate_paid_payload(
                            args.provider,
                            plan,
                            state,
                            batch,
                            requests,
                            output / batch["payload_file"],
                            role,
                        )
                        transaction = apply_retry_aware_batch(
                            args.provider,
                            plan,
                            state,
                            batch_id,
                            rows,
                            requests,
                            role,
                            policy,
                        )
                        state.clear()
                        state.update(transaction)
                        if budget_exposure(state, args.provider) > cap + 1e-9:
                            state["blocked"] = {
                                "type": "budget_invariant_breach",
                                "at": now(),
                            }
                        save()
                    except Exception as error:
                        state["blocked"] = {
                            "type": "retry_result_validation_requires_review",
                            "local_id": batch_id,
                            "details": safe_error(error),
                            "at": now(),
                        }
                        save()
                        return 2
                    if state.get("blocked"):
                        return 2
                    continue
                try:
                    resolved = resolve_results(args.provider, batch, rows, requests)
                except ValueError:
                    state["blocked"] = {
                        "type": "result_coverage_mismatch",
                        "local_id": batch["local_id"],
                        "at": now(),
                    }
                    save()
                    return 2
                # Commit all row updates and charges atomically. A crash before
                # save replays cached results, never another paid submission.
                errors = []
                unknown_cost = False
                for item, body, provider_error in resolved:
                    if body and body.get("usage"):
                        result = apply_result(plan, state, item, body)
                        unknown_cost = unknown_cost or result["cost_usd"] is None
                        if not result["ok"]:
                            errors.append(result["error"])
                    else:
                        result = {
                            "ok": False,
                            "error": provider_error or "missing_response_usage",
                        }
                        unknown_cost = unknown_cost or provider_error is None
                        state["conversations"][item["response_id"]]["error"] = result[
                            "error"
                        ]
                        errors.append(result["error"])
                    if provider_error and result["ok"]:
                        state["conversations"][item["response_id"]]["error"] = (
                            provider_error
                        )
                        errors.append(provider_error)
                batch["status"] = "accounting_unknown" if unknown_cost else "completed"
                batch["applied_at"] = now()
                batch["request_errors"] = len(errors)
                if errors:
                    state["blocked"] = {
                        "type": "paid_result_requires_review",
                        "local_id": batch["local_id"],
                        "error_count": len(errors),
                        "at": now(),
                    }
                if provider_cost(state, args.provider) > cap + 1e-9:
                    state["blocked"] = {"type": "budget_invariant_breach", "at": now()}
                save()
                if state.get("blocked"):
                    return 2

            if not state.get("first_formal_batch_verified"):
                ids = state["first_formal_condition_ids"]
                if all(
                    state["conversations"][rid]["next_turn"] >= 1
                    and not state["conversations"][rid].get("error")
                    for rid in ids
                ):
                    state["first_formal_batch_verified"] = True
                    state["first_formal_batch_verified_at"] = now()
                    save()
                    print(
                        json.dumps(
                            {
                                "event": "first_formal_batch_verified",
                                "provider": args.provider,
                                "retained_conversations": len(ids),
                            }
                        ),
                        flush=True,
                    )

            pending = pending_items(plan, state, args.provider)
            if not pending and not any(b["status"] in ACTIVE for b in state["batches"]):
                summary = summarize(plan, state, args.provider, cap)
                if (
                    summary["completed_conversations"] != len(plan["conditions"])
                    or summary["errored_conversations"]
                ):
                    state["blocked"] = {
                        "type": "incomplete_final_coverage",
                        "at": now(),
                    }
                    save()
                    return 2
                bundle = final_bundle(plan, state)
                if policy:
                    bundle["metadata"].update(
                        api_retry_policy=copy.deepcopy(policy),
                        automatic_retry_history=copy.deepcopy(
                            state.get("automatic_retry_history", [])
                        ),
                        unreported_attempt_charge_reservations=copy.deepcopy(
                            state.get("unreported_attempt_charge_reservations", [])
                        ),
                        physical_submitted_attempts=summary[
                            "physical_submitted_attempts"
                        ],
                        historical_failed_attempts=summary[
                            "historical_failed_attempts"
                        ],
                        billing_fully_settled=summary["billing_fully_settled"],
                    )
                final = output / "targets.json"
                atomic_write(final, bundle)
                atomic_write(
                    output / "completed.json",
                    {
                        **summary,
                        "ok": True,
                        "source_hashes": plan["source_hashes"],
                        "plan_digest": plan["plan_digest"],
                        "final_sha256": hashlib.sha256(final.read_bytes()).hexdigest(),
                        "finished_at": now(),
                    },
                )
                print(
                    json.dumps(
                        {
                            "event": "generation_completed",
                            "provider": args.provider,
                            "cost_usd": provider_cost(state, args.provider),
                        }
                    ),
                    flush=True,
                )
                return 0
            while (
                sum(b["status"] in ACTIVE for b in state["batches"])
                < config["execution"]["max_in_flight_batches"]
            ):
                busy = {
                    custom_id
                    for b in state["batches"]
                    if b["status"] in ACTIVE
                    for custom_id in b["custom_ids"]
                }
                candidates = [item for item in pending if item["custom_id"] not in busy]
                if policy:
                    candidates = retry_candidates(state, candidates)
                if not state.get("first_formal_batch_verified"):
                    candidates = [
                        item
                        for item in candidates
                        if item["response_id"] in state["first_formal_condition_ids"]
                        and item["turn_index"] == 0
                    ]
                available = (
                    cap
                    - provider_cost(state, args.provider)
                    - active_reservations(state)
                    - unreported_charge_reservations(state)
                )
                chosen = []
                reserved = 0.0
                for item in candidates[: config["execution"]["max_batch_requests"]]:
                    value = reservation_usd(item, role)
                    if reserved + value > available:
                        break
                    chosen.append(
                        {"item": item, "body": request_body(args.provider, role, item)}
                    )
                    reserved += value
                if not chosen:
                    if candidates and not any(
                        b["status"] in ACTIVE for b in state["batches"]
                    ):
                        state["blocked"] = {"type": "budget_cap_reached", "at": now()}
                        save()
                        return 2
                    break
                rendered = (
                    "\n".join(
                        json_bytes(r).decode()
                        for r in payload_records(args.provider, chosen)
                    )
                    + "\n"
                )
                digest = hashlib.sha256(rendered.encode()).hexdigest()
                attempts = {
                    record["item"]["custom_id"]: physical_attempts(
                        state, record["item"]["custom_id"]
                    )
                    + 1
                    for record in chosen
                }
                namespace = (
                    stable_digest(
                        {"payload_sha256": digest, "logical_attempt_numbers": attempts},
                        length=24,
                    )
                    if any(number > 1 for number in attempts.values())
                    else digest[:24]
                )
                local_id = "batch_" + namespace
                if any(b["local_id"] == local_id for b in state["batches"]):
                    raise ValueError("Refusing a duplicate paid batch payload")
                payload_file = "batches/" + local_id + ".jsonl"
                manifest_file = "batches/" + local_id + ".manifest.json"
                atomic_write(output / payload_file, rendered, raw=True)
                atomic_write(output / manifest_file, chosen)
                batch = {
                    "local_id": local_id,
                    "study_id": config["study_id"],
                    "status": "prepared",
                    "request_sha256": digest,
                    "payload_file": payload_file,
                    "manifest_file": manifest_file,
                    "request_count": len(chosen),
                    "custom_ids": [r["item"]["custom_id"] for r in chosen],
                    "reservation_usd": reserved,
                    "prepared_at": now(),
                }
                if policy:
                    batch["logical_attempt_numbers"] = attempts
                    for custom_id in attempts:
                        queued = (state.get("automatic_retry_queue") or {}).get(
                            custom_id
                        )
                        if queued:
                            queued.update(status="inflight", retry_batch_id=local_id)
                state["batches"].append(batch)
                if budget_exposure(state, args.provider) > cap + 1e-9:
                    raise ValueError(
                        "Budget reservation would exceed the configured cap"
                    )
                save()
                try:
                    if policy:
                        validate_paid_payload(
                            args.provider,
                            plan,
                            state,
                            batch,
                            chosen,
                            output / payload_file,
                            role,
                        )
                    transport.create(batch, output / payload_file, save)
                except Exception as error:
                    state["blocked"] = {
                        "type": "submission_error_no_automatic_retry",
                        "details": safe_error(error),
                        "local_id": local_id,
                        "at": now(),
                    }
                    if batch["status"] in {"creating", "uploading"}:
                        batch["status"] = "creation_unknown"
                    save()
                    return 2
                print(
                    json.dumps(
                        {
                            "event": "batch_submitted",
                            "provider": args.provider,
                            "remote_id": batch["remote_id"],
                            "requests": len(chosen),
                            "reservation_usd": round(reserved, 6),
                        }
                    ),
                    flush=True,
                )
            save()
            if args.advance_once:
                print(
                    json.dumps(summarize(plan, state, args.provider, cap)), flush=True
                )
                return 0
            time.sleep(config["execution"]["poll_seconds"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--provider", choices=("openai", "anthropic"), required=True)
    parser.add_argument(
        "--retry-policy",
        type=Path,
        help="Explicit opt-in to the separately authorized bounded logical retry policy",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--plan-only", action="store_true")
    group.add_argument("--status", action="store_true")
    group.add_argument("--advance-once", action="store_true")
    args = parser.parse_args()
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    try:
        return run(args)
    except Exception as error:
        print(
            json.dumps({"event": "runner_stopped", "error": safe_error(error)}),
            flush=True,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
