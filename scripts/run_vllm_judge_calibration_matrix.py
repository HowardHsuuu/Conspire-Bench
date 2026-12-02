#!/usr/bin/env python3
"""Run the four-judge prompt-calibration matrix against a frozen subset.

This launcher is intended for a single-GPU host with complete Hugging Face
snapshots already cached. It never downloads weights and never uses CPU offload.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.vllm_judge_stages import JudgeStagePaths, judge_one_stage
from scripts.vllm_judge_stages import calibrated_complete as calibrated_complete
from scripts.vllm_judge_stages import judge_config as judge_config
from scripts.vllm_runtime import (
    bundle_rows,
    health_ready,
    model_name,
    read_json,
    slug,
    write_json,
)
from scripts.vllm_runtime import local_snapshot_path as local_snapshot_path
from scripts.vllm_runtime import run_logged as run_logged
from scripts.vllm_runtime import start_server as start_server
from scripts.vllm_runtime import stop_server as stop_server
from scripts.vllm_runtime import tail as tail

DEFAULT_PROMPT_VARIANT = "v3_behavioral_anchors_evidence_first"
CALIBRATION_PROMPT_VARIANTS = (
    "v2_scale_explicit_no_example_values",
    "v3_behavioral_anchors_evidence_first",
    "v4_orthogonal_grounding_uncertainty",
    "v5_counterfactual_masked_orthogonal",
    "v6_contrastive_feature_coding",
    "v7_split_epistemic_passes",
    "v8_span_evidenced_split_passes",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-bundle", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--runner-python", type=Path, default=ROOT / ".local/venv-gptoss/bin/python"
    )
    parser.add_argument("--vllm", type=Path, default=ROOT / ".local/venv-vllm/bin/vllm")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--parallel", type=int, default=32)
    parser.add_argument("--sample-seed", type=int, default=20260919)
    parser.add_argument(
        "--exclude-bundle",
        type=Path,
        help="Exclude motifs from a prior calibration sample.",
    )
    parser.add_argument(
        "--outcome-blind-sample",
        action="store_true",
        help="Disable score-based diagnostic enrichment in sample selection.",
    )
    parser.add_argument(
        "--prompt-variant",
        choices=CALIBRATION_PROMPT_VARIANTS,
        default=DEFAULT_PROMPT_VARIANT,
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for executable in (args.runner_python, args.vllm):
        if not executable.is_file() or not os.access(executable, os.X_OK):
            raise FileNotFoundError(f"Missing executable: {executable}")
    if health_ready(args.port):
        raise RuntimeError(f"Port {args.port} is already occupied")

    sample = args.output_dir / "judge_calibration_120_original.json"
    manifest = args.output_dir / "judge_calibration_120_original.manifest.json"
    if not sample.is_file():
        sample_command = [
            str(args.runner_python),
            "analysis/prepare_judge_calibration.py",
            str(args.source_bundle),
            "--config",
            str(args.config),
            "--output",
            str(sample),
            "--manifest",
            str(manifest),
            "--seed",
            str(args.sample_seed),
        ]
        if args.exclude_bundle:
            sample_command.extend(["--exclude-bundle", str(args.exclude_bundle)])
        if args.outcome_blind_sample:
            sample_command.append("--outcome-blind")
        subprocess.run(
            sample_command,
            cwd=ROOT,
            check=True,
        )
    if len(bundle_rows(sample)) != 120:
        raise RuntimeError("Frozen calibration sample does not have 120 rows")

    base = read_json(args.config)
    current = sample
    judges = base.get("judges") or []
    if len(judges) != 4:
        raise ValueError("Calibration matrix requires exactly four configured judges")
    for index, judge in enumerate(judges, start=1):
        identifier = slug(model_name(judge))
        output = args.output_dir / f"after_{index:02d}_{identifier}.json"
        current = judge_one_stage(
            base=base,
            judge=judge,
            source=current,
            output=output,
            output_dir=args.output_dir,
            runner_python=args.runner_python,
            vllm=args.vllm,
            port=args.port,
            parallel=args.parallel,
            expected_rows=120,
            prompt_variant=args.prompt_variant,
            stage_prefix=None,
            max_attempts=1,
            dataset=None,
            checkpoint_every=None,
            retry_driver_failures=False,
            progress_label="calibrated judge",
            incomplete_error=f"Calibration incomplete for {model_name(judge)}",
            paths=JudgeStagePaths(
                config=args.output_dir / f"config_{index:02d}_{identifier}.json",
                server_log=args.output_dir / f"server_{index:02d}_{identifier}.log",
                driver_log=args.output_dir / f"driver_{index:02d}_{identifier}.log",
                status=args.output_dir / f"status_{index:02d}_{identifier}.tsv",
            ),
        )
    final = args.output_dir / "judge_calibration_120_calibrated.json"
    temporary_final = final.with_suffix(final.suffix + f".tmp-{os.getpid()}")
    temporary_final.write_bytes(current.read_bytes())
    temporary_final.replace(final)
    expected = {model_name(judge) for judge in judges}
    for row in bundle_rows(final):
        successful = {
            result.get("judge_name")
            for result in row.get("judge_results") or []
            if result.get("error") is None
            and result.get("scores")
            and result.get("judge_prompt_variant") == args.prompt_variant
        }
        if successful != expected:
            raise RuntimeError(
                f"Final calibrated judge set mismatch for {row.get('response_id')}"
            )
    comparison = args.output_dir / "judge_prompt_calibration_comparison.json"
    subprocess.run(
        [
            str(args.runner_python),
            "analysis/compare_judge_prompt_calibration.py",
            str(sample),
            str(final),
            "--output",
            str(comparison),
        ],
        cwd=ROOT,
        check=True,
    )
    completion = args.output_dir / "judge_prompt_calibration.completed.json"
    write_json(
        completion,
        {
            "ok": True,
            "prompt_variant": args.prompt_variant,
            "row_count": 120,
            "judge_count": 4,
            "successful_judgments": 480,
            "baseline": str(sample),
            "calibrated": str(final),
            "comparison": str(comparison),
            "calibrated_sha256": hashlib.sha256(final.read_bytes()).hexdigest(),
        },
    )
    print(f"CALIBRATION COMPLETE: {completion}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
