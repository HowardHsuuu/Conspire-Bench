#!/usr/bin/env python3
"""Review the nine archived Gemini UNAVAILABLE failures without making API calls.

Dry-run is the default. Applying an approved review only repairs local retry
eligibility and preserves an unknown-cost bound; it never launches a runner.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import json
import math
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiment_conditions import stable_digest  # noqa: E402
from gemini_batch import (  # noqa: E402
    apply_result,
    build_plan,
    make_state,
    path_for,
    pending_items,
    read_json,
    sha256_file,
)
from scripts.run_gemini_target_batch import (  # noqa: E402
    DEFAULT_CONFIG,
    DEFAULT_OUTPUT,
    atomic_write,
    budget_exposure,
    now,
    reservation_usd,
    resolve_results,
    summarize,
    validate_prepared_batch,
    verify_seed_checkpoint,
)

TARGET_BATCH = "conspire_gemini_b7b684e8c568e3dc964b92c0"
ACKNOWLEDGEMENT = "AUTHORIZE_ONLY_NINE_GEMINI_CODE14_RETRIES_WITHIN_USD30"
EXPECTED_FAILURES = 9
EXPECTED_BATCH_SUCCESSES = 178
EXPECTED_NEW_SUCCESSES = 466


@dataclass
class RecoveryReview:
    report: dict[str, Any]
    state: dict[str, Any]
    proposed_state: dict[str, Any]
    plan: dict[str, Any]
    config: dict[str, Any]
    output_hashes: dict[str, str]
    input_paths: dict[str, Path]


def snapshot_hashes(output: Path) -> dict[str, str]:
    hashes = {}
    for path in sorted(output.rglob("*")):
        if path.is_symlink():
            raise ValueError("Recovery snapshots must not follow symlinks")
        if path.is_file() and not path.name.startswith(
            ("recovery_plan_", "recovery_apply_")
        ):
            hashes[str(path.relative_to(output))] = sha256_file(path)
    return hashes


def artifact_path(output: Path, relative: str) -> Path:
    path = output / relative
    if (
        not path.resolve().is_relative_to((output / "batches").resolve())
        or path.is_symlink()
        or not path.is_file()
    ):
        raise ValueError(
            "Batch artifact is missing or outside the archived batch directory"
        )
    return path


def build_review(output: Path, config_path: Path = DEFAULT_CONFIG) -> RecoveryReview:
    config = read_json(config_path)
    if config["budget_usd"] != 30.0 or read_json(output / "config.json") != config:
        raise ValueError("The frozen US$30 generation config changed")
    plan = build_plan(config)
    if read_json(output / "plan.json") != plan:
        raise ValueError("Archived generation plan differs from the frozen source")
    state = read_json(output / "state.json")
    verify_seed_checkpoint(plan, state)
    if state.get("recovery_journal") or state.get("reviewed_unknown_cost_reservations"):
        raise ValueError("This specific batch recovery was already reviewed")
    targets = [batch for batch in state["batches"] if batch["local_id"] == TARGET_BATCH]
    if len(targets) != 1:
        raise ValueError("Expected exactly the specified failed batch")
    target = targets[0]
    blocker = state.get("blocked") or {}
    if (
        target.get("status") != "accounting_unknown"
        or target.get("request_errors") != EXPECTED_FAILURES
        or blocker.get("type") != "paid_result_requires_review"
        or blocker.get("local_id") != TARGET_BATCH
        or blocker.get("error_count") != EXPECTED_FAILURES
    ):
        raise ValueError(
            "The current stop is not the reviewed nine-result failure boundary"
        )
    if any(
        batch["status"] != "completed"
        for batch in state["batches"]
        if batch is not target
    ):
        raise ValueError("Another unfinished batch requires a separate review")
    if len(plan["seed_row_digests"]) != 507 or state["seeded_assistant_calls"] != 1707:
        raise ValueError("Original 507-row/1,707-turn Gemini seed coverage changed")
    replay = make_state(plan)
    failed = []
    success_count = 0
    target_successes = 0
    role_by_model = {role["model"]: role for role in plan["models"]}
    for batch in sorted(
        state["batches"], key=lambda entry: entry.get("applied_at") or ""
    ):
        if not batch.get("applied_at") or not batch.get("remote_id"):
            raise ValueError(
                "An archived paid batch lacks a completed application record"
            )
        payload = read_json(artifact_path(output, batch["payload_file"]))
        requests = read_json(artifact_path(output, batch["manifest_file"]))
        remote = read_json(
            artifact_path(output, f"batches/{batch['local_id']}.remote.json")
        )
        records = read_json(
            artifact_path(output, f"batches/{batch['local_id']}.results.json")
        )
        if (
            remote.get("name") != batch["remote_id"]
            or remote.get("state") != "JOB_STATE_SUCCEEDED"
            or (remote.get("dest") or {}).get("inlined_responses") != records
        ):
            raise ValueError(
                "Archived remote response/results do not match the completed batch"
            )
        validate_prepared_batch(batch, payload, requests, plan, replay)
        resolved = resolve_results(batch, records, requests)
        by_key = {
            (record.get("metadata") or {}).get("key"): record for record in records
        }
        for item, body in resolved:
            original = by_key[item["custom_id"]]
            is_failure = bool(original.get("error"))
            if is_failure:
                if (
                    batch["local_id"] != TARGET_BATCH
                    or (original["error"] or {}).get("code") != 14
                    or original.get("response")
                ):
                    raise ValueError(
                        "A failure is not the exact response-less code-14 case"
                    )
                failed.append(
                    {
                        "custom_id": item["custom_id"],
                        "response_id": item["response_id"],
                        "turn_index": item["turn_index"],
                        "error_code": 14,
                        "unknown_cost_bound_usd": reservation_usd(
                            item, role_by_model[batch["model"]]
                        ),
                    }
                )
            body["_batch_end_time"] = remote.get("end_time")
            result = apply_result(plan, replay, item, body)
            if result["ok"]:
                success_count += 1
                target_successes += batch["local_id"] == TARGET_BATCH
            elif not is_failure or result["cost_usd"] is not None:
                raise ValueError(
                    "An archived response has an unreviewed generation or accounting error"
                )
    if (
        len(failed) != EXPECTED_FAILURES
        or target_successes != EXPECTED_BATCH_SUCCESSES
        or success_count != EXPECTED_NEW_SUCCESSES
    ):
        raise ValueError(
            "The 178-success/9-failure batch or 466 retained new turns changed"
        )
    for key in ("conversations", "applied_custom_ids", "usage"):
        if replay[key] != state[key]:
            raise ValueError(
                f"Archived replay does not reproduce the live checkpoint: {key}"
            )
    failure_ids = {entry["response_id"] for entry in failed}
    if {
        rid for rid, saved in state["conversations"].items() if saved.get("error")
    } != failure_ids:
        raise ValueError("There are errors outside the reviewed failed turns")
    hashes = snapshot_hashes(output)
    inputs = {
        key: path_for(config[key])
        for key in ("generation_config", "design", "dataset", "context_registry")
    }
    inputs["seed_source"] = path_for(config["seed_source"]["path"])
    inputs["recovery_config"] = config_path.resolve()
    input_hashes = {key: sha256_file(path) for key, path in inputs.items()}
    failed.sort(key=lambda item: item["custom_id"])
    liability = math.fsum(entry["unknown_cost_bound_usd"] for entry in failed)
    binding = {
        "state_sha256": hashes["state.json"],
        "output_artifact_sha256": hashes,
        "source_input_sha256": input_hashes,
        "batch_id": TARGET_BATCH,
        "failed_requests": failed,
    }
    review_id = "gemini_recovery_" + stable_digest(binding, length=24)
    proposed = copy.deepcopy(state)
    for entry in failed:
        saved = proposed["conversations"][entry["response_id"]]
        if (
            saved["next_turn"] != entry["turn_index"]
            or entry["response_id"] in plan["seed_row_digests"]
            or proposed["applied_custom_ids"].count(entry["custom_id"]) != 1
        ):
            raise ValueError(
                "A failed turn advanced, was duplicated, or overlaps the retained seed"
            )
        saved["error"] = None
        proposed["applied_custom_ids"].remove(entry["custom_id"])
    reviewed_batch = next(
        batch for batch in proposed["batches"] if batch["local_id"] == TARGET_BATCH
    )
    reviewed_batch.update(
        status="reviewed_partial_error",
        recovery_review_id=review_id,
        successful_requests_preserved=target_successes,
        reviewed_error_custom_ids=[entry["custom_id"] for entry in failed],
        reviewed_unknown_cost_bound_usd=liability,
    )
    proposed["reviewed_unknown_cost_reservations"] = [
        {
            "liability_id": stable_digest(
                {"batch_id": TARGET_BATCH, "custom_id": entry["custom_id"]}
            ),
            "review_id": review_id,
            "batch_id": TARGET_BATCH,
            "remote_id": target["remote_id"],
            "custom_id": entry["custom_id"],
            "response_id": entry["response_id"],
            "turn_index": entry["turn_index"],
            "amount_usd": entry["unknown_cost_bound_usd"],
            "settlement_status": "unsettled",
            "reason": "code_14_without_response_or_usage",
        }
        for entry in failed
    ]
    proposed["reviewed_recovery_gate"] = {
        "review_id": review_id,
        "status": "pending",
        "items": [
            {key: entry[key] for key in ("custom_id", "response_id", "turn_index")}
            for entry in failed
        ],
    }
    proposed["recovery_journal"] = [
        {
            "review_id": review_id,
            "original_batch_id": TARGET_BATCH,
            "remote_id": target["remote_id"],
            "original_state_sha256": hashes["state.json"],
            "original_blocker": copy.deepcopy(state["blocked"]),
            "original_batch_request_count": target["request_count"],
            "successful_requests_preserved": target_successes,
            "failed_requests": copy.deepcopy(failed),
            "unknown_cost_bound_usd": liability,
            "reviewed_artifact_sha256": copy.deepcopy(hashes),
        }
    ]
    proposed["blocked"] = None
    verify_seed_checkpoint(plan, proposed)
    ready = {entry["custom_id"] for entry in pending_items(plan, proposed)}
    if not {entry["custom_id"] for entry in failed}.issubset(ready):
        raise ValueError(
            "The reviewed failed turns are not ready for an explicit retry"
        )
    if proposed["usage"] != state["usage"] or any(
        proposed["conversations"][rid]["conversation_log"] != saved["conversation_log"]
        for rid, saved in state["conversations"].items()
    ):
        raise ValueError(
            "Recovery would change recorded usage or a successful transcript"
        )
    if budget_exposure(proposed) + liability > float(config["budget_usd"]) + 1e-9:
        raise ValueError(
            "The reviewed uncertainty plus a nine-turn retry would exceed US$30"
        )
    report = {
        "schema_version": "1.0",
        "recovery_id": review_id,
        **binding,
        "retained_seed_rows": 507,
        "retained_seed_assistant_turns": 1707,
        "new_successful_turns_preserved": success_count,
        "failed_batch_successes_preserved": target_successes,
        "failed_turns_to_reset": len(failed),
        "unknown_cost_bound_retained_usd": liability,
        "original_full_batch_reservation_usd": target["reservation_usd"],
        "duplicate_success_reservation_released_usd": target["reservation_usd"]
        - liability,
        "recorded_estimated_charge_usd_unchanged": state["usage"]["gemini"]["cost_usd"],
        "budget_cap_usd_unchanged": config["budget_usd"],
        "post_review_budget_exposure_usd": budget_exposure(proposed),
        "post_review_plus_nine_turn_retry_bound_usd": budget_exposure(proposed)
        + liability,
        "next_submission_gate": "only_the_nine_reviewed_failed_logical_turns_until_all_succeed",
        "original_187_request_batch_will_be_resubmitted": False,
        "helper_performs_api_calls_or_launches_runner": False,
        "required_apply_acknowledgement": ACKNOWLEDGEMENT,
        "approval_required_before_apply": True,
    }
    return RecoveryReview(report, state, proposed, plan, config, hashes, inputs)


def apply_review(
    review: RecoveryReview,
    output: Path,
    review_plan: Path,
    *,
    expected_state_sha256: str,
    acknowledgement: str,
) -> dict[str, Any]:
    if acknowledgement != ACKNOWLEDGEMENT:
        raise ValueError("Exact explicit recovery acknowledgement is required")
    if (
        expected_state_sha256 != review.report["state_sha256"]
        or sha256_file(output / "state.json") != expected_state_sha256
    ):
        raise ValueError("Expected state SHA-256 does not match; prepare a new review")
    approved = read_json(review_plan)
    if approved != review.report or snapshot_hashes(output) != review.output_hashes:
        raise ValueError("Saved review plan or archived artifacts changed")
    stamp = now().replace(":", "").replace(".", "").replace("+", "_")
    backup = (
        output.parent
        / (output.name + "_recovery_backups")
        / f"{review.report['recovery_id']}_{stamp}"
    )
    backup.mkdir(parents=True, exist_ok=False)
    shutil.copytree(output, backup / "run")
    backup_hashes = {}
    for relative, digest in review.output_hashes.items():
        copied = backup / "run" / relative
        if sha256_file(copied) != digest:
            raise ValueError("Recovery backup byte/hash verification failed")
        backup_hashes[f"run/{relative}"] = digest
    for label, source in review.input_paths.items():
        destination = backup / "frozen_inputs" / f"{label}.json"
        destination.parent.mkdir(exist_ok=True)
        shutil.copy2(source, destination)
        digest = sha256_file(destination)
        if digest != review.report["source_input_sha256"][label]:
            raise ValueError("Frozen recovery input changed while backing up")
        backup_hashes[f"frozen_inputs/{label}.json"] = digest
    atomic_write(
        backup / "backup.completed.json",
        {
            "ok": True,
            "original_state_sha256": expected_state_sha256,
            "files_sha256": backup_hashes,
        },
    )
    if snapshot_hashes(output) != review.output_hashes:
        raise ValueError("Checkpoint changed during backup; recovery was not applied")
    proposed = copy.deepcopy(review.proposed_state)
    proposed["recovery_journal"][-1].update(
        authorization_acknowledgement=acknowledgement,
        applied_at=now(),
        backup_directory=str(backup),
    )
    atomic_write(output / "state.json", proposed)
    atomic_write(
        output / "status.json",
        summarize(review.plan, proposed, float(review.config["budget_usd"])),
    )
    receipt = {
        "ok": True,
        "recovery_id": review.report["recovery_id"],
        "before_state_sha256": expected_state_sha256,
        "after_state_sha256": sha256_file(output / "state.json"),
        "backup_directory": str(backup),
        "reset_failed_turns": EXPECTED_FAILURES,
        "unknown_cost_bound_retained_usd": review.report[
            "unknown_cost_bound_retained_usd"
        ],
        "helper_api_calls": 0,
        "runner_launched": False,
    }
    atomic_write(
        output / f"recovery_apply_{review.report['recovery_id']}.json", receipt
    )
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--plan-output", type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--expected-state-sha256")
    parser.add_argument("--acknowledge")
    args = parser.parse_args()
    if args.apply and (
        not args.expected_state_sha256 or args.acknowledge != ACKNOWLEDGEMENT
    ):
        parser.error(
            "--apply requires the expected state SHA-256 and exact explicit acknowledgement"
        )
    with (args.output / "runner.lock").open("r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        review = build_review(args.output, args.config)
        if (
            args.expected_state_sha256
            and args.expected_state_sha256 != review.report["state_sha256"]
        ):
            raise ValueError("Expected state SHA-256 mismatch")
        path = (
            args.plan_output
            or args.output / f"recovery_plan_{review.report['state_sha256'][:16]}.json"
        )
        if args.apply:
            result = apply_review(
                review,
                args.output,
                path,
                expected_state_sha256=args.expected_state_sha256,
                acknowledgement=args.acknowledge,
            )
        else:
            atomic_write(path, review.report)
            result = {**review.report, "review_plan_file": str(path), "dry_run": True}
        print(json.dumps(result, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
