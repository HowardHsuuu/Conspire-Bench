from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.run_jev_full_matrix import append_record, load_latest_records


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


if __name__ == "__main__":
    unittest.main()
