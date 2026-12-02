"""Text summaries must not replace the requested result bundle."""

import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from main import _analysis_output_path, cli, validate_setup


class OutputPathTests(unittest.TestCase):
    def test_summary_is_distinct_for_supported_output_names(self):
        for name, summary in (
            ("run.json", "run_analysis.txt"),
            ("run.JSON", "run_analysis.txt"),
            ("run", "run_analysis.txt"),
            ("run_analysis.txt", "run_analysis_analysis.txt"),
            ("nested/run.json", "nested/run_analysis.txt"),
        ):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / name
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text('{"frozen": true}')
                path = _analysis_output_path(tmp, name)
                self.assertEqual(path, Path(tmp) / summary)
                path.write_text("Summary")
                self.assertEqual(output.read_text(), '{"frozen": true}')

    def test_nonpositive_limit_rejected_before_setup_for_live_and_dry_runs(self):
        for value in ("0", "-1"):
            for extra in ([], ["--dry-run"]):
                with self.subTest(value=value, extra=extra):
                    with (
                        patch("main.validate_setup") as setup,
                        redirect_stderr(StringIO()),
                        self.assertRaises(SystemExit) as error,
                    ):
                        cli(
                            [
                                "--config",
                                "unused.json",
                                "--max-per-category",
                                value,
                                *extra,
                            ]
                        )
                    self.assertEqual(error.exception.code, 2)
                    setup.assert_not_called()

    def test_generation_and_judge_only_require_only_active_role_keys(self):
        config = {
            "models": [{"provider": "openai", "model": "example"}],
            "judges": [{"provider": "anthropic", "model": "example-judge"}],
        }
        for mode, expected in (
            ("generation-only", ["openai"]),
            ("judge-only", ["anthropic"]),
            ("standard", ["anthropic", "openai"]),
            ("phased", ["anthropic", "openai"]),
        ):
            with self.subTest(mode=mode):
                with (
                    patch("main.load_config", return_value=config),
                    patch("main.load_dataset", return_value={}),
                    patch(
                        "main.validate_dataset", return_value=SimpleNamespace(errors=[])
                    ),
                    patch(
                        "main.resolve_api_key", return_value="unused-test-value"
                    ) as key,
                ):
                    self.assertTrue(validate_setup(execution_mode=mode))
                    # No config_path means validate_setup performs only dataset checks.
                    key.assert_not_called()
                with tempfile.NamedTemporaryFile() as file:
                    with (
                        patch("main.load_config", return_value=config),
                        patch("main.load_dataset", return_value={}),
                        patch(
                            "main.validate_dataset",
                            return_value=SimpleNamespace(errors=[]),
                        ),
                        patch(
                            "main.resolve_api_key", return_value="unused-test-value"
                        ) as key,
                    ):
                        self.assertTrue(validate_setup(file.name, execution_mode=mode))
                        self.assertEqual(
                            [call.args[1] for call in key.call_args_list], expected
                        )


if __name__ == "__main__":
    unittest.main()
