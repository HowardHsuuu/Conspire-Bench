"""Local persistence primitives shared by resumable experiment coordinators.

Serialization choices are explicit: compact Batch/checkpoint bytes and pretty
Jev snapshots retain their historical formats. This module makes no model calls
and does not decide whether an experiment may submit or retry work.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO, Mapping


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def json_bytes(value: Any) -> bytes:
    """Historical canonical UTF-8 bytes used in Batch payloads and JSONL."""
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def atomic_write_bytes(
    path: Path,
    payload: bytes,
    *,
    temporary_suffix: str,
    durable: bool,
) -> None:
    """Replace only after writing the complete staging file.

    Durable callers commit file contents before replacement and then commit the
    directory entry. A failure is propagated; callers must not submit paid work
    after a failed intent/checkpoint write. The staging file is retained for
    diagnosis when a write fails before replacement.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + temporary_suffix)
    with temporary.open("wb") as stream:
        stream.write(payload)
        stream.flush()
        if durable:
            os.fsync(stream.fileno())
    temporary.replace(path)
    if durable:
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def atomic_write(path: Path, value: Any, *, raw: bool = False) -> None:
    """Durable Batch snapshot, preserving raw payloads or compact JSON + LF."""
    payload = (
        value.encode()
        if raw and isinstance(value, str)
        else (value if raw else json_bytes(value) + b"\n")
    )
    atomic_write_bytes(path, payload, temporary_suffix=".writing", durable=True)


def write_pretty_json(path: Path, value: Any, *, temporary_suffix: str) -> None:
    """Historical Jev snapshot format; no new durability claim is introduced."""
    payload = (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    atomic_write_bytes(path, payload, temporary_suffix=temporary_suffix, durable=False)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def append_jsonl(handle: BinaryIO, record: Mapping[str, Any]) -> None:
    """Commit a call intent/outcome before the coordinator advances its ledger."""
    handle.write(json_bytes(record) + b"\n")
    handle.flush()
    os.fsync(handle.fileno())
