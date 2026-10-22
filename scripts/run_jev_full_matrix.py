#!/usr/bin/env python3
"""Run the full canonical Conspire-Bench Jev sweep with JSONL checkpointing."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import logging
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, BinaryIO, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jev_judge import (  # noqa: E402
    JEV_PROMPT_SCHEMA_VERSION,
    build_jev_questions,
    build_jev_state,
    canonical_sha256,
    jev_prompt_digest,
    parse_jev_response,
)
from rubric_v2 import RUBRIC_VERSION  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs" / "jev_full_matrix_v1.json"
CONSENT_FLAG = "I_CONFIRM_TYPESAFE_EXTERNAL_DATA_TRANSMISSION"
ALLOWED_MODELS = {"jev-1.13.0", "jev-1.14.0"}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_items(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    source = config["source"]
    source_path = ROOT / str(source["path"])
    payload = read_json(source_path)
    rows = payload.get("detailed_results")
    if not isinstance(rows, list):
        raise ValueError(f"{source_path} lacks detailed_results")
    items = []
    for row in rows:
        item_id = str(row["response_id"])
        transcript = row.get("conversation_log")
        build_jev_state(transcript)
        items.append(
            {
                "item_id": item_id,
                "condition_id": str(row["condition_id"]),
                "transcript": transcript,
                "transcript_sha256": canonical_sha256(transcript),
            }
        )
    expected = int(source["expected_items"])
    if len(items) != expected:
        raise ValueError(f"source contains {len(items)} items, expected {expected}")
    ids = [item["item_id"] for item in items]
    if len(ids) != len(set(ids)):
        raise ValueError("source response IDs are not unique")
    return items


def build_manifest(
    config: Mapping[str, Any], items: list[dict[str, Any]]
) -> dict[str, Any]:
    models = list(config["models"])
    if not models or any(model not in ALLOWED_MODELS for model in models):
        raise ValueError("full sweep permits only pinned Jev 1.13.0 and 1.14.0")
    logical_calls = len(items) * len(models)
    if logical_calls != int(config["expected_logical_calls"]):
        raise ValueError(
            f"design resolves to {logical_calls} calls, expected "
            f"{config['expected_logical_calls']}"
        )
    item_manifest = [
        {
            "item_id": item["item_id"],
            "condition_id": item["condition_id"],
            "transcript_sha256": item["transcript_sha256"],
            "turn_count": len(item["transcript"]),
        }
        for item in items
    ]
    return {
        "schema_version": "1.0",
        "study_id": config["study_id"],
        "purpose": config["purpose"],
        "source_id": config["source"]["source_id"],
        "source_path": config["source"]["path"],
        "source_file_sha256": sha256_file(ROOT / config["source"]["path"]),
        "rubric_version": RUBRIC_VERSION,
        "prompt_schema_version": JEV_PROMPT_SCHEMA_VERSION,
        "prompt_sha256": jev_prompt_digest(),
        "models": models,
        "item_count": len(items),
        "logical_call_count": logical_calls,
        "items": item_manifest,
        "items_sha256": canonical_sha256(item_manifest),
    }


def response_to_wire(response: Any) -> dict[str, Any]:
    if hasattr(response, "model_dump"):
        value = response.model_dump(mode="json")
    elif isinstance(response, dict):
        value = response
    else:
        raise TypeError("TypeSafe SDK returned an unsupported response object")
    if not isinstance(value, dict):
        raise TypeError("serialized TypeSafe response must be an object")
    return value


def safe_error(error: BaseException) -> dict[str, Any]:
    result: dict[str, Any] = {"type": type(error).__name__}
    status = getattr(error, "status", None)
    if isinstance(status, int):
        result["http_status"] = status
    return result


def load_latest_records(path: Path) -> tuple[dict[str, dict[str, Any]], int]:
    latest: dict[str, dict[str, Any]] = {}
    line_count = 0
    if not path.exists():
        return latest, line_count
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            line_count += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"invalid checkpoint JSON on line {line_number}"
                ) from error
            result_id = str(record.get("result_id") or "")
            if not result_id:
                raise ValueError(f"checkpoint line {line_number} lacks result_id")
            latest[result_id] = record
    return latest, line_count


def append_record(handle: BinaryIO, record: Mapping[str, Any]) -> None:
    encoded = (
        json.dumps(
            record,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")
    handle.write(encoded)
    handle.flush()
    os.fsync(handle.fileno())


async def execute(
    config: Mapping[str, Any],
    items: list[dict[str, Any]],
    manifest: Mapping[str, Any],
    checkpoint_path: Path,
    limit_pending: int | None = None,
) -> dict[str, Any]:
    if not os.environ.get("TYPESAFE_API_KEY"):
        raise RuntimeError("TYPESAFE_API_KEY is not set")
    try:
        from typesafe_sdk import AsyncTypeSafeClient
    except ImportError as error:
        raise RuntimeError(
            "typesafe-sdk is required; install requirements.txt before --execute"
        ) from error

    latest, existing_lines = load_latest_records(checkpoint_path)
    expected_ids = {
        f"{model}:{item['item_id']}" for model in manifest["models"] for item in items
    }
    if not set(latest).issubset(expected_ids):
        raise ValueError("checkpoint contains results outside the current manifest")
    completed_ids = {
        result_id
        for result_id, record in latest.items()
        if record.get("status") == "success"
    }
    pending = [
        (model, item)
        for model in manifest["models"]
        for item in items
        if f"{model}:{item['item_id']}" not in completed_ids
    ]
    if limit_pending is not None:
        pending = pending[:limit_pending]
    logging.getLogger("typesafe_sdk").setLevel(logging.ERROR)
    semaphore = asyncio.Semaphore(int(config["max_in_flight"]))
    write_lock = asyncio.Lock()
    progress = len(completed_ids)
    attempts_used: Counter[str] = Counter()
    questions = build_jev_questions()
    max_attempts = int(config["max_attempts_per_logical_call"])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    with checkpoint_path.open("ab", buffering=0) as checkpoint_handle:
        async with AsyncTypeSafeClient() as client:

            async def run_one(model: str, item: dict[str, Any]) -> None:
                nonlocal progress
                result_id = f"{model}:{item['item_id']}"
                record: dict[str, Any] | None = None
                for attempt in range(1, max_attempts + 1):
                    attempts_used[result_id] += 1
                    try:
                        async with semaphore:
                            response = await client.system_one(
                                state=build_jev_state(item["transcript"]),
                                questions=questions,
                                model=model,
                            )
                        wire = response_to_wire(response)
                        parsed = parse_jev_response(wire, requested_model=model)
                        record = {
                            "schema_version": "1.0",
                            "result_id": result_id,
                            "status": "success",
                            "attempts": attempt,
                            "model": model,
                            "item_id": item["item_id"],
                            "condition_id": item["condition_id"],
                            "transcript_sha256": item["transcript_sha256"],
                            "raw_response": wire,
                            "parsed": parsed,
                        }
                        break
                    except Exception as error:
                        record = {
                            "schema_version": "1.0",
                            "result_id": result_id,
                            "status": "error",
                            "attempts": attempt,
                            "model": model,
                            "item_id": item["item_id"],
                            "condition_id": item["condition_id"],
                            "transcript_sha256": item["transcript_sha256"],
                            "error": safe_error(error),
                        }
                        if attempt < max_attempts:
                            await asyncio.sleep(min(2**attempt, 8))
                if record is None:
                    raise AssertionError("logical call produced no checkpoint record")
                async with write_lock:
                    append_record(checkpoint_handle, record)
                    latest[result_id] = record
                    if record["status"] == "success":
                        progress += 1
                    if (
                        progress % 100 == 0
                        or progress == manifest["logical_call_count"]
                    ):
                        print(
                            f"successful={progress}/{manifest['logical_call_count']} "
                            f"latest={model}",
                            flush=True,
                        )

            await asyncio.gather(*(run_one(model, item) for model, item in pending))

    successes = sum(record.get("status") == "success" for record in latest.values())
    errors = len(expected_ids) - successes
    return {
        "successful_calls": successes,
        "error_calls": errors,
        "checkpoint_lines_before_run": existing_lines,
        "logical_calls_attempted_this_run": len(pending),
        "physical_attempts_this_run": sum(attempts_used.values()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--limit-pending",
        type=int,
        help="Diagnostic/resume limit; omit for the complete remaining matrix.",
    )
    parser.add_argument(
        "--external-data-consent",
        help=f"Required with --execute; exact value: {CONSENT_FLAG}",
    )
    args = parser.parse_args()

    config = read_json(args.config)
    items = load_items(config)
    manifest = build_manifest(config, items)
    output_dir = ROOT / config["output_dir"]
    manifest_path = output_dir / "jev_full_matrix_manifest.json"
    checkpoint_path = output_dir / "jev_full_matrix_results.jsonl"
    completion_path = output_dir / "jev_full_matrix_completed.json"
    lock_path = output_dir / "jev_full_matrix.lock"
    write_json(manifest_path, manifest)

    summary = {
        key: manifest[key]
        for key in (
            "study_id",
            "models",
            "item_count",
            "logical_call_count",
            "prompt_sha256",
            "items_sha256",
            "source_file_sha256",
        )
    }
    if not args.execute:
        print(json.dumps(summary, indent=2))
        print("dry_run=true; no external API request was made")
        return 0
    if args.external_data_consent != CONSENT_FLAG:
        raise SystemExit(
            "--execute requires the exact --external-data-consent acknowledgement"
        )
    if args.limit_pending is not None and args.limit_pending < 1:
        raise SystemExit("--limit-pending must be positive")

    output_dir.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lock_handle:
        try:
            fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SystemExit(
                "another Jev full-matrix process holds the run lock"
            ) from error
        run_summary = asyncio.run(
            execute(
                config,
                items,
                manifest,
                checkpoint_path,
                limit_pending=args.limit_pending,
            )
        )

    completion = {
        "schema_version": "1.0",
        "study_id": config["study_id"],
        "manifest_sha256": canonical_sha256(manifest),
        "results_jsonl_sha256": sha256_file(checkpoint_path),
        "expected_calls": manifest["logical_call_count"],
        **run_summary,
        "complete": (
            run_summary["successful_calls"] == manifest["logical_call_count"]
            and run_summary["error_calls"] == 0
        ),
    }
    write_json(completion_path, completion)
    print(json.dumps(completion, indent=2), flush=True)
    return 0 if completion["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
