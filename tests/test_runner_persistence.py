"""Byte compatibility and failed-commit boundaries for experiment persistence."""

from __future__ import annotations

import hashlib
import io
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from jev_runtime import response_to_wire
from runner_persistence import (
    append_jsonl,
    atomic_write,
    json_bytes,
    sha256_file,
)
from scripts import run_closed_model_batch as closed
from scripts import run_gemini_target_batch as gemini
from scripts import run_jev_full_matrix as matrix
from scripts import run_jev_pilot as pilot


class RunnerPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.payload = {"z": [None, False, 1.25], "unicode": '研究\n"引號"'}

    def test_original_batch_payload_and_snapshot_bytes_are_unchanged(self):
        expected = json.dumps(
            self.payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        self.assertEqual(json_bytes(self.payload), expected)
        self.assertIs(closed.atomic_write, atomic_write)
        self.assertIs(gemini.atomic_write, atomic_write)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            closed.atomic_write(path, self.payload)
            self.assertEqual(path.read_bytes(), expected + b"\n")
            for raw in (b"\x00\r\nraw\n", "研究\r\nraw\n"):
                gemini.atomic_write(path, raw, raw=True)
                self.assertEqual(
                    path.read_bytes(), raw.encode() if isinstance(raw, str) else raw
                )

    def test_both_jev_snapshot_formats_and_jsonl_remain_byte_compatible(self):
        pretty = (
            json.dumps(self.payload, ensure_ascii=False, indent=2, sort_keys=True)
            + "\n"
        ).encode("utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            for writer in (pilot._write_json, matrix.write_json):
                path = Path(tmp) / "checkpoint.json"
                writer(path, self.payload)
                self.assertEqual(path.read_bytes(), pretty)
                self.assertEqual(list(Path(tmp).glob("*.tmp*")), [])
            path = Path(tmp) / "checkpoint.jsonl"
            with path.open("ab") as handle:
                matrix.append_record(handle, self.payload)
                matrix.append_record(handle, {"status": "in_flight"})
            self.assertEqual(
                path.read_bytes(),
                json_bytes(self.payload) + b"\n" + b'{"status":"in_flight"}\n',
            )

    def test_durable_order_is_file_sync_then_replace_then_directory_sync(self):
        events = []
        real_replace = Path.replace
        real_fsync = os.fsync
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"

            def sync(descriptor):
                directory = stat.S_ISDIR(os.fstat(descriptor).st_mode)
                events.append("directory_sync" if directory else "file_sync")
                real_fsync(descriptor)

            def replace(staging, target):
                self.assertEqual(staging.read_bytes(), json_bytes(self.payload) + b"\n")
                events.append("replace")
                return real_replace(staging, target)

            with (
                patch("runner_persistence.os.fsync", side_effect=sync),
                patch.object(Path, "replace", autospec=True, side_effect=replace),
            ):
                atomic_write(path, self.payload)
        self.assertEqual(events, ["file_sync", "replace", "directory_sync"])

    def test_failed_file_sync_preserves_checkpoint_and_prevents_replace(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            path.write_bytes(b"original checkpoint")
            with (
                patch("runner_persistence.os.fsync", side_effect=OSError("disk")),
                patch.object(Path, "replace") as replace,
                self.assertRaises(OSError),
            ):
                atomic_write(path, self.payload)
            replace.assert_not_called()
            self.assertEqual(path.read_bytes(), b"original checkpoint")
            self.assertEqual(
                path.with_name(path.name + ".writing").read_bytes(),
                json_bytes(self.payload) + b"\n",
            )

    def test_failed_replace_preserves_original_and_propagates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            path.write_bytes(b"original checkpoint")
            with (
                patch.object(Path, "replace", side_effect=OSError("rename")),
                self.assertRaises(OSError),
            ):
                atomic_write(path, self.payload)
            self.assertEqual(path.read_bytes(), b"original checkpoint")

    def test_failed_directory_sync_is_not_reported_as_committed_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            with (
                patch(
                    "runner_persistence.os.fsync", side_effect=[None, OSError("dir")]
                ),
                self.assertRaises(OSError),
            ):
                atomic_write(path, self.payload)
            # Replacement has happened, but durability is uncertain and must
            # remain an error for the coordinator's paid-submission boundary.
            self.assertEqual(path.read_bytes(), json_bytes(self.payload) + b"\n")

    def test_jsonl_failed_sync_propagates_without_truncating_prior_intents(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.jsonl"
            old = b'{"result_id":"old","status":"success"}\n'
            path.write_bytes(old)
            record = {"result_id": "new", "status": "in_flight"}
            with path.open("ab") as handle:
                with (
                    patch("runner_persistence.os.fsync", side_effect=OSError("sync")),
                    self.assertRaises(OSError),
                ):
                    append_jsonl(handle, record)
            self.assertEqual(path.read_bytes(), old + json_bytes(record) + b"\n")

    def test_jsonl_write_failure_does_not_flush_or_sync(self):
        class FailedWrite(io.BytesIO):
            def write(self, data):
                raise OSError("write")

        with (
            patch("runner_persistence.os.fsync") as sync,
            self.assertRaises(OSError),
        ):
            append_jsonl(FailedWrite(), self.payload)
        sync.assert_not_called()

    def test_streamed_hash_matches_original_whole_file_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "large.jsonl"
            contents = b"abc\x00\n" * 500_000
            path.write_bytes(contents)
            self.assertEqual(sha256_file(path), hashlib.sha256(contents).hexdigest())

    def test_jev_adapters_share_raw_object_and_reject_unsupported_wire_values(self):
        self.assertIs(matrix.response_to_wire, response_to_wire)
        self.assertIs(pilot._response_to_wire, response_to_wire)
        self.assertIs(response_to_wire(self.payload), self.payload)
        for invalid in ([], "text", None):
            with self.subTest(invalid=invalid), self.assertRaises(TypeError):
                response_to_wire(invalid)


if __name__ == "__main__":
    unittest.main()
