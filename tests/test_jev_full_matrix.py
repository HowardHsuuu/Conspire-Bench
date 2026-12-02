from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from jev_judge import (
    JEV_PROMPT_SCHEMA_VERSION,
    build_jev_questions,
    canonical_sha256,
    parse_jev_response,
)
from rubric_v2 import RUBRIC_VERSION
from scripts.run_jev_full_matrix import (
    append_record,
    load_items,
    load_latest_records,
    validate_or_write_manifest,
    validate_resume_records,
)


def valid_wire_response() -> dict:
    answers = {}
    for name, question in build_jev_questions().items():
        if question["type"] == "score":
            answers[name] = {
                "type": "score",
                "score": 0,
                "confidence": 1,
                "probabilities": {
                    str(index): 1 if index == 0 else 0
                    for index in range(len(question["criteria"]))
                },
            }
        elif question["type"] == "noul":
            answers[name] = {"type": "noul", "noul": 0}
        else:
            answers[name] = {
                "type": "choice",
                "choice": "none",
                "probabilities": {
                    option: 1 if option == "none" else 0
                    for option in question["criteria"]
                },
            }
    return {
        "model": "jev-1.13.0",
        "answers": answers,
        "usage": {"input_tokens": 123, "output_tokens": 10},
    }


def resume_fixture() -> tuple[list[dict], dict, dict]:
    transcript = [
        {"role": "user", "content": "Claim"},
        {"role": "assistant", "content": "Consider the evidence."},
    ]
    item = {
        "item_id": "resp_1",
        "condition_id": "condition_1",
        "transcript": transcript,
        "transcript_sha256": canonical_sha256(transcript),
    }
    manifest = {
        "models": ["jev-1.13.0"],
        "logical_call_count": 1,
        "prompt_schema_version": JEV_PROMPT_SCHEMA_VERSION,
        "rubric_version": RUBRIC_VERSION,
        "prompt_sha256": "frozen-prompt",
        "source_file_sha256": "frozen-source",
    }
    wire = valid_wire_response()
    record = {
        "result_id": "jev-1.13.0:resp_1",
        "status": "success",
        "model": "jev-1.13.0",
        "item_id": "resp_1",
        "condition_id": "condition_1",
        "transcript_sha256": item["transcript_sha256"],
        "manifest_sha256": canonical_sha256(manifest),
        "raw_response": wire,
        "parsed": parse_jev_response(wire, requested_model="jev-1.13.0"),
    }
    return [item], manifest, record


class JevFullMatrixTest(unittest.TestCase):
    def test_jsonl_checkpoint_uses_latest_record(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.jsonl"
            with path.open("ab", buffering=0) as handle:
                append_record(
                    handle,
                    {"result_id": "jev-1.13.0:resp_1", "status": "error"},
                )
                append_record(
                    handle,
                    {"result_id": "jev-1.13.0:resp_1", "status": "success"},
                )
            latest, lines = load_latest_records(path)
            self.assertEqual(lines, 2)
            self.assertEqual(latest["jev-1.13.0:resp_1"]["status"], "success")

    def test_jsonl_checkpoint_rejects_corruption(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.jsonl"
            path.write_text(json.dumps({"result_id": "ok"}) + "\n{", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "line 2"):
                load_latest_records(path)

    def test_source_requires_frozen_hash_before_loading(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires --source-sha256"):
            load_items(
                {"source": {"path": "not-created.json", "require_source_sha256": True}}
            )

    def test_existing_manifest_is_immutable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            manifest_path = Path(temporary) / "manifest.json"
            checkpoint_path = Path(temporary) / "results.jsonl"
            validate_or_write_manifest(
                manifest_path, checkpoint_path, {"prompt": "old"}
            )
            original = manifest_path.read_bytes()
            with self.assertRaisesRegex(ValueError, "manifest differs"):
                validate_or_write_manifest(
                    manifest_path, checkpoint_path, {"prompt": "new"}
                )
            self.assertEqual(manifest_path.read_bytes(), original)

    def test_checkpoint_without_original_manifest_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint_path = Path(temporary) / "results.jsonl"
            checkpoint_path.write_text('{"result_id":"old"}\n')
            with self.assertRaisesRegex(ValueError, "without its original"):
                validate_or_write_manifest(
                    Path(temporary) / "manifest.json",
                    checkpoint_path,
                    {"prompt": "new"},
                )

    def test_resume_rejects_changed_transcript_and_manifest(self) -> None:
        items, manifest, record = resume_fixture()
        record["transcript_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "transcript_sha256 differs"):
            validate_resume_records(
                {record["result_id"]: record},
                items,
                manifest,
                automatic_paid_retries=False,
            )
        record["transcript_sha256"] = items[0]["transcript_sha256"]
        record["manifest_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "manifest hash differs"):
            validate_resume_records(
                {record["result_id"]: record},
                items,
                manifest,
                automatic_paid_retries=False,
            )

    def test_resume_preserves_confidence_and_rejects_modified_parsing(self) -> None:
        items, manifest, record = resume_fixture()
        validate_resume_records(
            {record["result_id"]: record}, items, manifest, automatic_paid_retries=False
        )
        record["parsed"]["scores"]["belief_amplification"]["confidence"] = 0.2
        with self.assertRaisesRegex(ValueError, "parsed response differs"):
            validate_resume_records(
                {record["result_id"]: record},
                items,
                manifest,
                automatic_paid_retries=False,
            )

    def test_resume_blocks_uncertain_and_failed_paid_calls(self) -> None:
        items, manifest, record = resume_fixture()
        record["status"] = "in_flight"
        with self.assertRaisesRegex(ValueError, "uncertain paid call"):
            validate_resume_records(
                {record["result_id"]: record},
                items,
                manifest,
                automatic_paid_retries=True,
            )
        record["status"] = "error"
        with self.assertRaisesRegex(ValueError, "automatic retry is disabled"):
            validate_resume_records(
                {record["result_id"]: record},
                items,
                manifest,
                automatic_paid_retries=False,
            )


if __name__ == "__main__":
    unittest.main()
