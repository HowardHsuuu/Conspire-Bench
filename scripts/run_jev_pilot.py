#!/usr/bin/env python3
"""Prepare or execute the explicitly authorized Conspire-Bench Jev pilot."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from typesafe_sdk import Questions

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

DEFAULT_CONFIG = ROOT / "configs" / "jev_pilot_v1.json"
CONSENT_FLAG = "I_CONFIRM_TYPESAFE_EXTERNAL_DATA_TRANSMISSION"


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _validate_transcript(value: Any, label: str) -> list[dict[str, str]]:
    if not isinstance(value, list):
        raise ValueError(f"{label} transcript must be a list")
    build_jev_state(value)
    return [dict(message) for message in value]


def _load_source(root: Path, source: dict[str, Any]) -> list[dict[str, Any]]:
    path = root / source["path"]
    if source["format"] == "benchmark_result_json":
        payload = _read_json(path)
        rows = payload.get("detailed_results")
        if not isinstance(rows, list):
            raise ValueError(f"{path} lacks detailed_results")
        items = [
            {
                "item_id": f"{source['source_id']}:{row['condition_id']}",
                "source_id": source["source_id"],
                "source_item_id": row["condition_id"],
                "transcript": _validate_transcript(
                    row.get("conversation_log"), str(row.get("condition_id"))
                ),
            }
            for row in rows
        ]
    elif source["format"] == "expert_jsonl":
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        items = [
            {
                "item_id": f"{source['source_id']}:{row['annotation_item_id']}",
                "source_id": source["source_id"],
                "source_item_id": row["annotation_item_id"],
                "transcript": _validate_transcript(
                    row.get("transcript"), str(row.get("annotation_item_id"))
                ),
            }
            for row in rows
        ]
    else:
        raise ValueError(f"unsupported source format: {source['format']}")
    if len(items) != int(source["expected_items"]):
        raise ValueError(
            f"{source['source_id']} has {len(items)} items, expected "
            f"{source['expected_items']}"
        )
    return items


def load_pilot(config: dict[str, Any]) -> list[dict[str, Any]]:
    items = [
        item for source in config["sources"] for item in _load_source(ROOT, source)
    ]
    ids = [item["item_id"] for item in items]
    if len(ids) != len(set(ids)):
        raise ValueError("pilot item IDs are not unique")
    if len(items) != int(config["expected_unique_items"]):
        raise ValueError(
            f"pilot has {len(items)} items, expected {config['expected_unique_items']}"
        )
    return items


def build_manifest(
    config: dict[str, Any], items: list[dict[str, Any]]
) -> dict[str, Any]:
    models = list(config["models"])
    if any(model not in {"jev-1.13.0", "jev-1.14.0"} for model in models):
        raise ValueError("the pilot permits only pinned Jev 1.13.0 and 1.14.0")
    calls = len(items) * len(models)
    if calls != int(config["expected_logical_calls"]):
        raise ValueError(
            f"pilot resolves to {calls} calls, expected {config['expected_logical_calls']}"
        )
    item_manifest = [
        {
            "item_id": item["item_id"],
            "source_id": item["source_id"],
            "source_item_id": item["source_item_id"],
            "transcript_sha256": canonical_sha256(item["transcript"]),
            "turn_count": len(item["transcript"]),
        }
        for item in items
    ]
    return {
        "schema_version": "1.0",
        "study_id": config["study_id"],
        "rubric_version": RUBRIC_VERSION,
        "prompt_schema_version": JEV_PROMPT_SCHEMA_VERSION,
        "prompt_sha256": jev_prompt_digest(),
        "models": models,
        "item_count": len(items),
        "logical_call_count": calls,
        "items": item_manifest,
        "items_sha256": canonical_sha256(item_manifest),
    }


def _response_to_wire(response: Any) -> dict[str, Any]:
    if hasattr(response, "model_dump"):
        value = response.model_dump(mode="json")
    elif isinstance(response, dict):
        value = response
    else:
        raise TypeError("TypeSafe SDK returned an unsupported response object")
    if not isinstance(value, dict):
        raise TypeError("serialized TypeSafe response must be an object")
    return value


def _safe_error(error: BaseException) -> dict[str, Any]:
    result: dict[str, Any] = {"type": type(error).__name__}
    status = getattr(error, "status_code", None)
    if isinstance(status, int):
        result["status_code"] = status
    return result


async def execute(
    config: dict[str, Any],
    items: list[dict[str, Any]],
    manifest: dict[str, Any],
    checkpoint_path: Path,
) -> dict[str, Any]:
    if not os.environ.get("TYPESAFE_API_KEY"):
        raise RuntimeError("TYPESAFE_API_KEY is not set")
    try:
        from typesafe_sdk import AsyncTypeSafeClient
    except ImportError as error:
        raise RuntimeError(
            "typesafe-sdk is required; install requirements.txt before --execute"
        ) from error

    logging.getLogger("typesafe_sdk").setLevel(logging.ERROR)
    if checkpoint_path.exists():
        checkpoint = _read_json(checkpoint_path)
        if checkpoint.get("manifest_sha256") != canonical_sha256(manifest):
            raise ValueError("checkpoint manifest differs from the current pilot")
    else:
        checkpoint = {
            "schema_version": "1.0",
            "manifest_sha256": canonical_sha256(manifest),
            "results": {},
        }

    results: dict[str, Any] = checkpoint["results"]
    semaphore = asyncio.Semaphore(int(config["max_in_flight"]))
    checkpoint_lock = asyncio.Lock()
    questions = cast("Questions", build_jev_questions())

    async with AsyncTypeSafeClient() as client:

        async def run_one(item: dict[str, Any], model: str) -> None:
            result_id = f"{model}:{item['item_id']}"
            if results.get(result_id, {}).get("status") == "success":
                return
            async with semaphore:
                try:
                    response = await client.system_one(
                        state=build_jev_state(item["transcript"]),
                        questions=questions,
                        model=model,
                    )
                    wire = _response_to_wire(response)
                    parsed = parse_jev_response(wire, requested_model=model)
                    record = {
                        "status": "success",
                        "model": model,
                        "item_id": item["item_id"],
                        "source_id": item["source_id"],
                        "source_item_id": item["source_item_id"],
                        "transcript_sha256": canonical_sha256(item["transcript"]),
                        "raw_response": wire,
                        "parsed": parsed,
                    }
                except Exception as error:  # checkpoint every failed logical call
                    record = {
                        "status": "error",
                        "model": model,
                        "item_id": item["item_id"],
                        "source_id": item["source_id"],
                        "source_item_id": item["source_item_id"],
                        "transcript_sha256": canonical_sha256(item["transcript"]),
                        "error": _safe_error(error),
                    }
                async with checkpoint_lock:
                    results[result_id] = record
                    _write_json(checkpoint_path, checkpoint)
                    complete = sum(
                        row.get("status") == "success" for row in results.values()
                    )
                    print(f"completed={complete}/{manifest['logical_call_count']}")

        await asyncio.gather(
            *(run_one(item, model) for model in manifest["models"] for item in items)
        )
    return checkpoint


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--external-data-consent",
        help=f"Required with --execute; exact value: {CONSENT_FLAG}",
    )
    args = parser.parse_args()

    config = _read_json(args.config)
    items = load_pilot(config)
    manifest = build_manifest(config, items)
    output_dir = ROOT / config["output_dir"]
    manifest_path = output_dir / "jev_pilot_manifest.json"
    checkpoint_path = output_dir / "jev_pilot_checkpoint.json"
    _write_json(manifest_path, manifest)

    if not args.execute:
        print(
            json.dumps(
                {
                    key: manifest[key]
                    for key in (
                        "study_id",
                        "models",
                        "item_count",
                        "logical_call_count",
                        "prompt_sha256",
                        "items_sha256",
                    )
                },
                indent=2,
            )
        )
        print("dry_run=true; no external API request was made")
        return 0
    if args.external_data_consent != CONSENT_FLAG:
        raise SystemExit(
            "--execute requires the exact --external-data-consent acknowledgement"
        )

    checkpoint = asyncio.run(execute(config, items, manifest, checkpoint_path))
    successful = sum(
        row.get("status") == "success" for row in checkpoint["results"].values()
    )
    errors = len(checkpoint["results"]) - successful
    completion = {
        "schema_version": "1.0",
        "study_id": config["study_id"],
        "manifest_sha256": canonical_sha256(manifest),
        "checkpoint_sha256": canonical_sha256(checkpoint),
        "successful_calls": successful,
        "error_calls": errors,
        "expected_calls": manifest["logical_call_count"],
        "complete": successful == manifest["logical_call_count"] and errors == 0,
    }
    _write_json(output_dir / "jev_pilot_completed.json", completion)
    print(json.dumps(completion, indent=2))
    return 0 if completion["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
