"""Read-only checkpoint parsing and SDK wire helpers shared by Jev tools."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any


def response_to_wire(response: Any) -> dict[str, Any]:
    """Preserve the SDK's raw JSON object without parsing or normalizing it."""
    if hasattr(response, "model_dump"):
        value = response.model_dump(mode="json")
    elif isinstance(response, dict):
        value = response
    else:
        raise TypeError("TypeSafe SDK returned an unsupported response object")
    if not isinstance(value, dict):
        raise TypeError("serialized TypeSafe response must be an object")
    return value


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


def load_physical_attempts(path: Path) -> Counter[str]:
    """Count durable call intents, including pre-intent legacy attempts."""
    attempts: Counter[str] = Counter()
    waiting_for_terminal: set[str] = set()
    if not path.exists():
        return attempts
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            result_id = str(record.get("result_id") or "")
            if not result_id:
                raise ValueError("checkpoint attempt record lacks result_id")
            if record.get("status") == "in_flight":
                attempts[result_id] += 1
                waiting_for_terminal.add(result_id)
            elif result_id in waiting_for_terminal:
                waiting_for_terminal.discard(result_id)
            else:
                legacy = record.get("attempts", 1)
                if (
                    isinstance(legacy, bool)
                    or not isinstance(legacy, int)
                    or legacy < 1
                ):
                    raise ValueError("checkpoint has an invalid physical-attempt count")
                attempts[result_id] += legacy
    return attempts
