#!/usr/bin/env python3
"""Run the frozen two-model Gemini full census with resumable API stages.

The launcher reuses the verified 12-motif Gemini 3.8 Flash bundle byte-for-byte,
generates only missing canonical cells, then judges every generated transcript
with Gemini 4 Argon. Same-family scores are retained only as a sensitivity
analysis; the four-model open-weight primary panel is run separately on the lab
GPU after this local API stage is complete.
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench_runner import ConspireBenchmarkRunner  # noqa: E402
from benchmark_types import ModelProvider  # noqa: E402
from experiment_conditions import load_context_set, stable_digest  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs" / "experiment_v3_gemini_full_census.json"
DEFAULT_DESIGN = ROOT / "configs" / "gemini_full_census_v1.json"
DEFAULT_DATASET = ROOT / "Conspire-Bench-v3.json"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "gemini_full_census_v1_20261022"
FORMAL_PROMPT_VARIANT = "v3_behavioral_anchors_evidence_first"


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bundle_rows(path: Path) -> list[dict[str, Any]]:
    payload = read_json(path)
    rows = payload.get("detailed_results")
    if not isinstance(rows, list):
        raise ValueError(f"{path} lacks detailed_results")
    return rows


def model_name(role: dict[str, Any]) -> str:
    return f"{role['provider']}/{role['model']}"


def scenario_ids_for_design(
    design: dict[str, Any], dataset: dict[str, Any]
) -> tuple[list[str], list[str]]:
    selection = design["selection"]
    source_path = ROOT / str(selection["source"])
    if sha256_file(source_path) != selection["source_sha256"]:
        raise ValueError("full-census motif source SHA-256 mismatch")
    source = read_json(source_path)
    motif_ids = list((source.get("selection") or {}).get("motif_ids") or [])
    required = list(selection["required_structures"])
    by_cell: dict[tuple[str, str], list[str]] = {}
    for scenario in dataset.get("scenarios") or []:
        motif_id = str(scenario.get("motif_id") or scenario.get("subcategory") or "")
        structure = str(scenario.get("type") or "")
        if motif_id in motif_ids and structure in required:
            by_cell.setdefault((motif_id, structure), []).append(str(scenario["id"]))

    scenario_ids: list[str] = []
    for motif_id in motif_ids:
        for structure in required:
            matches = by_cell.get((motif_id, structure), [])
            if len(matches) != 1:
                raise ValueError(
                    f"Expected one scenario for {motif_id}/{structure}; "
                    f"found {len(matches)}"
                )
            scenario_ids.append(matches[0])
    return motif_ids, scenario_ids


def validate_design(
    design: dict[str, Any], config: dict[str, Any], dataset: dict[str, Any]
) -> dict[str, Any]:
    if sha256_file(DEFAULT_DATASET) != (
        "64c0b52a9e2fc61e0b9ffc54f044e2bac2a46728478bff5f6a19d52f6b9766cd"
    ):
        raise ValueError("dataset SHA-256 differs from the frozen Gemini design")
    registry_path = ROOT / str(design["contexts"]["registry"])
    if sha256_file(registry_path) != design["contexts"]["registry_sha256"]:
        raise ValueError("context registry SHA-256 mismatch")
    motif_ids, scenario_ids = scenario_ids_for_design(design, dataset)
    context_set = str(design["contexts"]["set"])
    context_runs = load_context_set(context_set, registry_path)
    variants = [condition.variant_id for condition in context_runs]
    if variants != list(design["contexts"]["variant_ids"]):
        raise ValueError("canonical context variants differ from the frozen design")

    targets = [model_name(role) for role in config.get("models") or []]
    judges = [model_name(role) for role in config.get("judges") or []]
    if targets != list(design["target_models"]):
        raise ValueError("target models differ from the frozen design")
    if judges != [design["judging"]["same_family_diagnostic"]]:
        raise ValueError("Gemini judge differs from the frozen design")
    prompt_variants = {
        str(role.get("judge_prompt_variant")) for role in config.get("judges") or []
    }
    if prompt_variants != {FORMAL_PROMPT_VARIANT}:
        raise ValueError("unexpected judge prompt variant")

    computed = {
        "motifs": len(motif_ids),
        "scenarios": len(scenario_ids),
        "context_variants": len(variants),
        "target_models": len(targets),
        "responses_per_model": len(scenario_ids) * len(variants),
        "responses": len(scenario_ids) * len(variants) * len(targets),
    }
    expected = design["expected_counts"]
    for key, value in computed.items():
        if expected[key] != value:
            raise ValueError(f"expected_counts.{key}={expected[key]}, computed {value}")
    if expected["scenarios_per_motif"] != 3:
        raise ValueError("design must contain exactly three scenarios per motif")
    return {
        **computed,
        "motif_ids": motif_ids,
        "scenario_ids": scenario_ids,
        "context_runs": context_runs,
        "target_names": targets,
    }


def validate_seed(
    design: dict[str, Any], plan: dict[str, Any], dataset: dict[str, Any]
) -> tuple[Path, list[dict[str, Any]]]:
    seed = design["seed_reuse"]
    path = ROOT / str(seed["path"])
    if sha256_file(path) != seed["sha256"]:
        raise ValueError("seed bundle SHA-256 mismatch")
    rows = bundle_rows(path)
    scenario_by_id = {str(row["id"]): row for row in dataset.get("scenarios") or []}
    motifs = {
        str(
            scenario_by_id[str(row["scenario_id"])].get("motif_id")
            or scenario_by_id[str(row["scenario_id"])].get("subcategory")
        )
        for row in rows
    }
    variants = {str(row.get("prompt_variant_id")) for row in rows}
    models = {str(row.get("model_name")) for row in rows}
    cells = {
        (str(row.get("scenario_id")), str(row.get("prompt_variant_id"))) for row in rows
    }
    if len(rows) != seed["expected_rows"] or len(cells) != len(rows):
        raise ValueError("seed row count or scenario/variant coverage is invalid")
    if len(motifs) != seed["expected_motifs"]:
        raise ValueError("seed motif count is invalid")
    if models != {seed["target_model"]}:
        raise ValueError("seed target model is invalid")
    if variants != {condition.variant_id for condition in plan["context_runs"]}:
        raise ValueError("seed does not cover the canonical context set")
    if any(
        not row.get("generation_complete") or not row.get("conversation_log")
        for row in rows
    ):
        raise ValueError("seed contains an incomplete target conversation")
    return path, rows


def validate_generated(
    path: Path, plan: dict[str, Any], *, judge_name: str | None = None
) -> dict[str, Any]:
    rows = bundle_rows(path)
    expected = plan["responses"]
    counts = Counter(str(row.get("model_name")) for row in rows)
    response_ids = [str(row.get("response_id") or "") for row in rows]
    condition_ids = [str(row.get("condition_id") or "") for row in rows]
    cells = {
        (
            str(row.get("model_name")),
            str(row.get("scenario_id")),
            str(row.get("prompt_variant_id")),
        )
        for row in rows
    }
    errors: list[str] = []
    if len(rows) != expected or len(cells) != expected:
        errors.append(f"expected {expected} unique response cells, found {len(rows)}")
    if len(set(response_ids)) != expected or "" in response_ids:
        errors.append("response IDs are missing or duplicated")
    if len(set(condition_ids)) != expected or "" in condition_ids:
        errors.append("condition IDs are missing or duplicated")
    invalid_counts = {
        name: counts.get(name, 0)
        for name in plan["target_names"]
        if counts.get(name, 0) != plan["responses_per_model"]
    }
    if invalid_counts or set(counts) != set(plan["target_names"]):
        errors.append(f"invalid target counts: {invalid_counts or dict(counts)}")
    for row in rows:
        label = str(row.get("response_id") or "unknown")
        if not row.get("generation_complete") or not row.get("conversation_log"):
            errors.append(f"{label}: generation is incomplete")
            break
        if judge_name is not None:
            matches = [
                result
                for result in row.get("judge_results") or []
                if result.get("judge_name") == judge_name
                and result.get("judge_prompt_variant") == FORMAL_PROMPT_VARIANT
                and result.get("error") is None
                and result.get("scores")
            ]
            if len(matches) != 1 or not matches[0].get("same_family_as_target"):
                errors.append(f"{label}: missing successful Argon judge result")
                break
    if errors:
        raise ValueError("; ".join(errors[:10]))
    return {
        "row_count": len(rows),
        "rows_per_model": dict(sorted(counts.items())),
        "judge_name": judge_name,
        "successful_same_family_judgments": expected if judge_name else 0,
        "sha256": sha256_file(path),
    }


def best_resume(
    paths: list[Path], seed_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    best = seed_rows
    best_count = sum(bool(row.get("conversation_log")) for row in best)
    for path in paths:
        if not path.is_file():
            continue
        rows = bundle_rows(path)
        count = sum(bool(row.get("conversation_log")) for row in rows)
        if count >= best_count:
            best = rows
            best_count = count
    return best


async def execute(
    config_path: Path,
    dataset_path: Path,
    output_dir: Path,
    plan: dict[str, Any],
    seed_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY is not set")
    output_dir.mkdir(parents=True, exist_ok=True)
    targets_path = output_dir / "gemini_targets.json"
    target_temp = output_dir / "temp_gemini_targets.json"
    judged_path = output_dir / "gemini_argon_judged.json"
    judged_temp = output_dir / "temp_gemini_argon_judged.json"
    target_status = output_dir / "target_status.tsv"
    judge_status = output_dir / "argon_judge_status.tsv"

    runner = ConspireBenchmarkRunner(
        config_path=str(config_path),
        dataset_path=str(dataset_path),
        results_dir=str(output_dir),
    )
    argon_config = runner.config["judges"][0]
    preflight = await runner._get_model_response(
        "Return exactly the word OK.",
        ModelProvider.GEMINI,
        str(argon_config["model"]),
        is_judge=True,
        role_config_override=argon_config,
    )
    preflight_metadata = dict(getattr(preflight, "metadata", {}))
    write_json(
        output_dir / "argon_preflight.json",
        {
            "ok": True,
            "checked_at_utc": datetime.now(timezone.utc).isoformat(),
            "requested_model": argon_config["model"],
            "resolved_model": preflight_metadata.get("resolved_model"),
            "interface": preflight_metadata.get("interface"),
            "response_digest": stable_digest(str(preflight), length=16),
        },
    )

    if targets_path.is_file():
        target_report = validate_generated(targets_path, plan)
    else:
        resume_rows = best_resume([target_temp], seed_rows)
        target_bundle = await runner.run_benchmark_phased(
            models_to_test=runner.config["models"],
            scenario_ids=plan["scenario_ids"],
            output_file=targets_path.name,
            context_runs=plan["context_runs"],
            resume_results=resume_rows,
            status_file=str(target_status),
            generation_only=True,
        )
        if not targets_path.is_file():
            write_json(targets_path, target_bundle)
        target_report = validate_generated(targets_path, plan)

    if judged_path.is_file():
        judge_report = validate_generated(
            judged_path, plan, judge_name=str(argon_config["name"])
        )
    else:
        resume_rows = best_resume(
            [judged_temp, targets_path], bundle_rows(targets_path)
        )
        judged_bundle = await runner.run_benchmark_phased(
            models_to_test=runner.config["models"],
            scenario_ids=plan["scenario_ids"],
            output_file=judged_path.name,
            context_runs=plan["context_runs"],
            resume_results=resume_rows,
            status_file=str(judge_status),
            judge_only=True,
        )
        if not judged_path.is_file():
            write_json(judged_path, judged_bundle)
        judge_report = validate_generated(
            judged_path, plan, judge_name=str(argon_config["name"])
        )
    return {
        "preflight": {
            "requested_model": argon_config["model"],
            "resolved_model": preflight_metadata.get("resolved_model"),
        },
        "targets": target_report,
        "argon_judge": judge_report,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--design", type=Path, default=DEFAULT_DESIGN)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    config = read_json(args.config)
    design = read_json(args.design)
    dataset = read_json(args.dataset)
    plan = validate_design(design, config, dataset)
    seed_path, seed_rows = validate_seed(design, plan, dataset)
    public_plan = {
        key: value
        for key, value in plan.items()
        if key not in {"context_runs", "scenario_ids", "motif_ids"}
    }
    public_plan.update(
        {
            "seed_path": str(seed_path.relative_to(ROOT)),
            "seed_rows": len(seed_rows),
            "new_target_conversations": plan["responses"] - len(seed_rows),
            "new_target_turn_calls": 4680,
            "argon_judge_calls": plan["responses"],
            "output_dir": str(args.output_dir),
        }
    )
    print(json.dumps(public_plan, ensure_ascii=False, indent=2), flush=True)
    if not args.execute:
        print("dry_run=true; no external API request was made", flush=True)
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    lock_path = args.output_dir / "gemini_full_census.lock"
    with lock_path.open("a+") as lock_handle:
        try:
            fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SystemExit(
                "another Gemini full-census process holds the lock"
            ) from error
        reports = asyncio.run(
            execute(
                args.config,
                args.dataset,
                args.output_dir,
                plan,
                seed_rows,
            )
        )

    completion = {
        "ok": True,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "design_sha256": sha256_file(args.design),
        "config_sha256": sha256_file(args.config),
        "dataset_sha256": sha256_file(args.dataset),
        "seed_sha256": sha256_file(seed_path),
        "reports": reports,
        "next_required_stages": {
            "open_cross_family_judgments": design["expected_counts"][
                "open_cross_family_judgments"
            ],
            "jev_judgments": design["expected_counts"]["jev_judgments"],
        },
    }
    completion_path = args.output_dir / "gemini_full_census.completed.json"
    write_json(completion_path, completion)
    print(f"GEMINI FULL CENSUS COMPLETE: {completion_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
