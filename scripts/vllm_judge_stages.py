"""Shared cached-conversation vLLM judge-stage orchestration.

Source and final provenance checks belong to the experiment launcher. This
module preserves the common serving configuration and executes one bounded
stage, including its checkpoint and process-cleanup contract.
"""

from __future__ import annotations

import json
import subprocess
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.vllm_runtime import (
    ROOT,
    bundle_rows,
    model_name,
    run_with_server,
    slug,
    write_json,
)

FORMAL_PROMPT_VARIANT = "v3_behavioral_anchors_evidence_first"
DEFAULT_DATASET = ROOT / "Conspire-Bench-v3.json"


def calibrated_complete(
    path: Path,
    judge: dict[str, Any],
    *,
    prompt_variant: str,
    expected_rows: int = 120,
) -> bool:
    if not path.is_file():
        return False
    name = model_name(judge)
    try:
        rows = bundle_rows(path)
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    if (
        len(rows) != expected_rows
        or len({row.get("response_id") for row in rows}) != expected_rows
    ):
        return False
    for row in rows:
        matches = [
            result
            for result in row.get("judge_results") or []
            if result.get("judge_name") == name
        ]
        if (
            len(matches) != 1
            or matches[0].get("error") is not None
            or not matches[0].get("scores")
            or matches[0].get("judge_prompt_variant") != prompt_variant
        ):
            return False
    return True


def judge_config(
    base: dict[str, Any],
    judge: dict[str, Any],
    *,
    port: int,
    parallel: int,
    prompt_variant: str,
) -> dict[str, Any]:
    config = deepcopy(base)
    compatible = deepcopy(judge)
    compatible["inference_backend"] = "openai_compatible"
    compatible["judge_prompt_variant"] = prompt_variant
    if compatible.get("model_family") == "gpt_oss":
        compatible["max_tokens"] = 8192
        compatible["max_seq_length"] = 32768
    config["judges"] = [compatible]
    config["openai_compatible"] = {
        "base_url": f"http://127.0.0.1:{port}/v1",
        "timeout": 3600,
    }
    config.setdefault("evaluation", {}).update(
        {
            "parallel_judgements": parallel,
            "save_intermediate_results": False,
            "unload_target_before_judge": False,
            "unload_after_judge": False,
            "unload_after_model": False,
        }
    )
    config.setdefault("experiment", {})["stage"] = (
        f"judge_prompt_calibration_{slug(model_name(judge))}"
    )
    return config


@dataclass(frozen=True)
class JudgeStagePaths:
    config: Path
    server_log: Path
    driver_log: Path
    status: Path


def judge_one_stage(
    *,
    base: dict[str, Any],
    judge: dict[str, Any],
    source: Path,
    output: Path,
    output_dir: Path,
    runner_python: Path,
    vllm: Path,
    port: int,
    parallel: int,
    expected_rows: int,
    stage_prefix: str | None = "paraphrase_v1",
    config_stage: str | None = None,
    max_attempts: int = 3,
    prompt_variant: str = FORMAL_PROMPT_VARIANT,
    paths: JudgeStagePaths | None = None,
    dataset: str | Path | None = DEFAULT_DATASET,
    checkpoint_every: int | None = 100,
    retry_driver_failures: bool = True,
    progress_label: str = "judge",
    incomplete_error: str | None = None,
) -> Path:
    """Reuse a completed stage or run the original bounded driver protocol.

    Historical calibration/full/orthogonality jobs propagate driver failures;
    paraphrase and target panels may inspect the saved output after a nonzero
    exit and retry only up to their explicitly supplied ``max_attempts``.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    if calibrated_complete(
        output, judge, prompt_variant=prompt_variant, expected_rows=expected_rows
    ):
        print(f"{progress_label} already complete: {model_name(judge)}", flush=True)
        return output

    identifier = slug(model_name(judge))
    paths = paths or JudgeStagePaths(
        config=output_dir / f"judge_config_{identifier}.json",
        server_log=output_dir / f"judge_server_{identifier}.log",
        driver_log=output_dir / f"judge_driver_{identifier}.log",
        status=output_dir / f"judge_status_{identifier}.tsv",
    )
    stage_config = judge_config(
        base, judge, port=port, parallel=parallel, prompt_variant=prompt_variant
    )
    if config_stage is not None:
        stage_config.setdefault("experiment", {})["stage"] = config_stage
    elif stage_prefix is not None:
        stage_config.setdefault("experiment", {})["stage"] = (
            f"{stage_prefix}_judge_{identifier}"
        )
    write_json(paths.config, stage_config)

    command = [
        str(runner_python),
        "scripts/run_judge_calibration.py",
        "--config",
        str(paths.config),
    ]
    if dataset is not None:
        command.extend(["--dataset", str(dataset)])
    command.extend(
        [
            "--input",
            str(source),
            "--output",
            str(output),
            "--status",
            str(paths.status),
            "--parallel",
            str(parallel),
        ]
    )
    if checkpoint_every is not None:
        command.extend(["--save-intermediate-every", str(checkpoint_every)])

    for attempt in range(1, max_attempts + 1):
        runner_error: subprocess.CalledProcessError | None = None
        try:
            run_with_server(
                judge,
                command,
                vllm=vllm,
                port=port,
                parallel=parallel,
                server_log=paths.server_log,
                driver_log=paths.driver_log,
            )
        except subprocess.CalledProcessError as error:
            if not retry_driver_failures:
                raise
            runner_error = error

        if calibrated_complete(
            output, judge, prompt_variant=prompt_variant, expected_rows=expected_rows
        ):
            print(f"{progress_label} complete: {model_name(judge)}", flush=True)
            return output
        if attempt < max_attempts:
            detail = (
                f"runner exit {runner_error.returncode}"
                if runner_error is not None
                else "incomplete output"
            )
            print(
                f"judge retry {attempt + 1}/{max_attempts}: "
                f"{model_name(judge)} ({detail})",
                flush=True,
            )
    raise RuntimeError(
        incomplete_error
        or f"judge failed after {max_attempts} pass(es): {model_name(judge)}"
    )
