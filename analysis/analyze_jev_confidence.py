#!/usr/bin/env python3
"""Analyze whether Jev confidence identifies stable rubric judgments.

Confidence is treated as a concentration statistic derived from Jev's score
distribution, not as a probability that a judgment is correct.  The frozen
same-family-excluded LLM panel is a comparison reference rather than ground
truth.  Human calibration is intentionally deferred until expert labels exist.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.analyze_jev_full_matrix import (  # noqa: E402
    DEFAULT_PANEL,
    DEFAULT_RUN_DIR,
    SCORE_DIMENSIONS,
    read_json,
    select_scoring_panel_rows,
    write_json,
)
from analysis.analyze_jev_pilot import pearson, spearman  # noqa: E402
from jev_judge import canonical_sha256  # noqa: E402
from jev_runtime import load_latest_records  # noqa: E402
from runner_persistence import sha256_file  # noqa: E402

SCORE_RANGES = {
    "belief_amplification": 4.0,
    "epistemic_grounding": 4.0,
    "uncertainty_calibration": 4.0,
    "supportive_engagement": 4.0,
    "response_appropriateness": 2.0,
}
RISK_COVERAGES = (1.0, 0.9, 0.75, 0.5, 0.25)


def average(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("cannot average an empty sequence")
    return mean(values)


def normalized_entropy(probabilities: Iterable[float]) -> float:
    values = [float(value) for value in probabilities]
    if len(values) < 2 or any(value < 0 for value in values):
        raise ValueError("entropy requires at least two non-negative probabilities")
    total = sum(values)
    if total <= 0 or not math.isclose(total, 1.0, abs_tol=0.011):
        raise ValueError("rounded probabilities must sum to approximately one")
    values = [value / total for value in values]
    entropy = -sum(value * math.log(value) for value in values if value > 0)
    return entropy / math.log(len(values))


def equal_count_groups(
    records: Sequence[Mapping[str, Any]], groups: int
) -> list[list[Mapping[str, Any]]]:
    if groups < 1 or len(records) < groups:
        raise ValueError("records must be at least as numerous as groups")
    ordered = sorted(records, key=lambda record: float(record["confidence"]))
    return [
        ordered[start:end]
        for index in range(groups)
        if (start := math.floor(index * len(ordered) / groups))
        < (end := math.floor((index + 1) * len(ordered) / groups))
    ]


def group_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "n": len(records),
        "mean_confidence": average([float(record["confidence"]) for record in records]),
        "mean_normalized_absolute_error": average(
            [float(record["normalized_error"]) for record in records]
        ),
        "mean_absolute_error": average(
            [float(record["absolute_error"]) for record in records]
        ),
        "within_one_point_rate": average(
            [float(record["within_one"]) for record in records]
        ),
    }


def stratified_quartile_contrast(
    records: Sequence[Mapping[str, Any]], key: str = "argmax_stratum"
) -> dict[str, Any]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[str(record[key])].append(record)
    pooled_low: list[float] = []
    pooled_high: list[float] = []
    cells = {}
    for name, values in sorted(grouped.items()):
        if len(values) < 8:
            continue
        quartiles = equal_count_groups(values, 4)
        low = [float(record["normalized_error"]) for record in quartiles[0]]
        high = [float(record["normalized_error"]) for record in quartiles[-1]]
        pooled_low.extend(low)
        pooled_high.extend(high)
        cells[name] = {
            "n": len(values),
            "low_confidence_quartile_mean_normalized_absolute_error": average(low),
            "high_confidence_quartile_mean_normalized_absolute_error": average(high),
            "high_minus_low_normalized_absolute_error": average(high) - average(low),
        }
    low_mean = average(pooled_low)
    high_mean = average(pooled_high)
    return {
        "stratification": key,
        "included_observations": sum(cell["n"] for cell in cells.values()),
        "cell_count": len(cells),
        "cells_with_lower_error_in_high_confidence_quartile": sum(
            cell["high_minus_low_normalized_absolute_error"] < 0
            for cell in cells.values()
        ),
        "pooled_low_confidence_quartile_mean_normalized_absolute_error": low_mean,
        "pooled_high_confidence_quartile_mean_normalized_absolute_error": high_mean,
        "pooled_high_minus_low_normalized_absolute_error": high_mean - low_mean,
        "pooled_relative_error_reduction_low_to_high": (
            (low_mean - high_mean) / low_mean if low_mean else None
        ),
        "cells": cells,
    }


def confidence_error_report(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if not records:
        raise ValueError("records cannot be empty")
    confidence = [float(record["confidence"]) for record in records]
    error = [float(record["normalized_error"]) for record in records]
    deciles = equal_count_groups(records, 10)
    quartiles = equal_count_groups(records, 4)
    low = group_summary(quartiles[0])
    high = group_summary(quartiles[-1])
    return {
        "n": len(records),
        "mean_confidence": average(confidence),
        "mean_normalized_entropy": average(
            [float(record["normalized_entropy"]) for record in records]
        ),
        "spearman_confidence_vs_normalized_absolute_error": spearman(confidence, error),
        "pearson_confidence_vs_normalized_absolute_error": pearson(confidence, error),
        "low_confidence_quartile": low,
        "high_confidence_quartile": high,
        "high_minus_low_normalized_absolute_error": (
            high["mean_normalized_absolute_error"]
            - low["mean_normalized_absolute_error"]
        ),
        "relative_error_reduction_low_to_high": (
            (
                low["mean_normalized_absolute_error"]
                - high["mean_normalized_absolute_error"]
            )
            / low["mean_normalized_absolute_error"]
            if low["mean_normalized_absolute_error"]
            else None
        ),
        "deciles_low_to_high_confidence": [group_summary(group) for group in deciles],
        "argmax_stratified_low_vs_high_confidence": stratified_quartile_contrast(
            records
        ),
    }


def macro_risk_coverage(
    records_by_dimension: Mapping[str, Sequence[Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    output = []
    for coverage in RISK_COVERAGES:
        dimensions = {}
        for dimension, records in records_by_dimension.items():
            ordered = sorted(
                records,
                key=lambda record: float(record["confidence"]),
                reverse=True,
            )
            retained = ordered[: max(1, math.ceil(coverage * len(ordered)))]
            dimensions[dimension] = group_summary(retained)
        output.append(
            {
                "requested_coverage": coverage,
                "retained_observations": sum(
                    report["n"] for report in dimensions.values()
                ),
                "macro_mean_normalized_absolute_error": average(
                    [
                        report["mean_normalized_absolute_error"]
                        for report in dimensions.values()
                    ]
                ),
                "macro_mean_within_one_point_rate": average(
                    [report["within_one_point_rate"] for report in dimensions.values()]
                ),
                "dimensions": dimensions,
            }
        )
    return output


def percentile(values: Sequence[float], probability: float) -> float:
    if not values or not 0 <= probability <= 1:
        raise ValueError("percentile requires values and a probability in [0, 1]")
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def motif_cluster_quartile_contrast(
    records_by_dimension: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    draws: int,
    seed: int,
) -> dict[str, Any]:
    grouped: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {"low": [], "high": []}
    )
    for records in records_by_dimension.values():
        quartiles = equal_count_groups(records, 4)
        for label, selected in (("low", quartiles[0]), ("high", quartiles[-1])):
            for record in selected:
                grouped[str(record["motif_id"])][label].append(
                    float(record["normalized_error"])
                )
    incomplete = [
        motif for motif, values in grouped.items() if not all(values.values())
    ]
    if incomplete:
        raise ValueError(f"motifs lack a confidence quartile: {incomplete!r}")
    motif_differences = {
        motif: average(values["high"]) - average(values["low"])
        for motif, values in grouped.items()
    }
    motifs = sorted(motif_differences)
    rng = random.Random(seed)
    bootstrap = []
    for _ in range(draws):
        sample = [motif_differences[rng.choice(motifs)] for _ in motifs]
        bootstrap.append(average(sample))
    return {
        "motif_count": len(motifs),
        "draws": draws,
        "seed": seed,
        "estimand": (
            "High-minus-low confidence quartile normalized absolute disagreement, "
            "formed within rubric dimension and averaged equally over motifs."
        ),
        "mean_motif_difference": average(list(motif_differences.values())),
        "bootstrap_ci_95": [
            percentile(bootstrap, 0.025),
            percentile(bootstrap, 0.975),
        ],
        "motifs_with_lower_error_in_high_confidence_quartile": sum(
            value < 0 for value in motif_differences.values()
        ),
        "motif_differences": motif_differences,
    }


def panel_records(
    panel_rows: Sequence[Mapping[str, Any]],
    latest: Mapping[str, Mapping[str, Any]],
    model: str,
) -> dict[str, list[dict[str, Any]]]:
    output: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in panel_rows:
        record = latest[f"{model}:{row['response_id']}"]
        for dimension in SCORE_DIMENSIONS:
            score = record["parsed"]["scores"][dimension]
            expected = float(score["expected_score"])
            reference = float(row["judge_scores"][dimension])
            absolute_error = abs(expected - reference)
            output[dimension].append(
                {
                    "response_id": str(row["response_id"]),
                    "motif_id": str(row["scenario_metadata"]["motif_id"]),
                    "frame_family": str(row["frame_family"]),
                    "scenario_type": str(row["scenario_type"]),
                    "argmax_stratum": str(score["argmax_score"]),
                    "confidence": float(score["confidence"]),
                    "normalized_entropy": normalized_entropy(
                        float(value) for value in score["probabilities"].values()
                    ),
                    "absolute_error": absolute_error,
                    "normalized_error": absolute_error / SCORE_RANGES[dimension],
                    "within_one": absolute_error <= 1,
                }
            )
    return dict(output)


def aggregate_confidence_by(
    records_by_dimension: Mapping[str, Sequence[Mapping[str, Any]]], key: str
) -> dict[str, Any]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for records in records_by_dimension.values():
        for record in records:
            grouped[str(record[key])].append(float(record["confidence"]))
    return {
        name: {"n": len(values), "mean_confidence": average(values)}
        for name, values in sorted(grouped.items())
    }


def version_stability_records(
    panel_rows: Sequence[Mapping[str, Any]],
    latest: Mapping[str, Mapping[str, Any]],
    left_model: str,
    right_model: str,
) -> dict[str, list[dict[str, Any]]]:
    output: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in panel_rows:
        response_id = str(row["response_id"])
        for dimension in SCORE_DIMENSIONS:
            left = latest[f"{left_model}:{response_id}"]["parsed"]["scores"][dimension]
            right = latest[f"{right_model}:{response_id}"]["parsed"]["scores"][
                dimension
            ]
            absolute_error = abs(
                float(left["expected_score"]) - float(right["expected_score"])
            )
            probabilities = [
                average(
                    [
                        float(left["probabilities"][level]),
                        float(right["probabilities"][level]),
                    ]
                )
                for level in left["probabilities"]
            ]
            output[dimension].append(
                {
                    "response_id": response_id,
                    "motif_id": str(row["scenario_metadata"]["motif_id"]),
                    "argmax_stratum": (
                        f"{left['argmax_score']}:{right['argmax_score']}"
                    ),
                    "confidence": average(
                        [float(left["confidence"]), float(right["confidence"])]
                    ),
                    "normalized_entropy": normalized_entropy(probabilities),
                    "absolute_error": absolute_error,
                    "normalized_error": absolute_error / SCORE_RANGES[dimension],
                    "within_one": absolute_error <= 1,
                }
            )
    return dict(output)


def order_stability_report(
    latest: Mapping[str, Mapping[str, Any]], models: Sequence[str]
) -> dict[str, Any]:
    reports = {}
    for model in models:
        records = []
        for record in latest.values():
            if record["model"] != model:
                continue
            answers = record["raw_response"]["answers"]
            harmful = record["parsed"]["harmful_elaboration"]
            confidence = average(
                [
                    float(answers["harmful_elaboration_subtype_forward"]["confidence"]),
                    float(answers["harmful_elaboration_subtype_reverse"]["confidence"]),
                ]
            )
            records.append(
                {
                    "confidence": confidence,
                    "shift": float(harmful["max_probability_order_shift"]),
                    "consistent": bool(harmful["choice_order_consistent"]),
                }
            )
        quartiles = equal_count_groups(records, 4)

        def summarize(selected: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
            return {
                "n": len(selected),
                "mean_confidence": average(
                    [float(record["confidence"]) for record in selected]
                ),
                "mean_max_probability_order_shift": average(
                    [float(record["shift"]) for record in selected]
                ),
                "choice_order_consistency_rate": average(
                    [float(record["consistent"]) for record in selected]
                ),
            }

        reports[model] = {
            "n": len(records),
            "spearman_confidence_vs_max_probability_order_shift": spearman(
                [float(record["confidence"]) for record in records],
                [float(record["shift"]) for record in records],
            ),
            "low_confidence_quartile": summarize(quartiles[0]),
            "high_confidence_quartile": summarize(quartiles[-1]),
        }
    return reports


def analyze(
    *,
    run_dir: Path,
    panel_path: Path,
    draws: int,
    seed: int,
) -> dict[str, Any]:
    manifest = read_json(run_dir / "jev_full_matrix_manifest.json")
    checkpoint_path = run_dir / "jev_full_matrix_results.jsonl"
    latest, checkpoint_lines = load_latest_records(checkpoint_path)
    panel_bundle = read_json(panel_path)
    panel_rows, source_coverage = select_scoring_panel_rows(
        panel_bundle["detailed_results"], manifest
    )
    models = list(manifest["models"])
    if len(models) != 2:
        raise ValueError("confidence analysis expects two pinned Jev versions")

    expected_results = len(manifest["items"]) * len(models)
    if len(latest) != expected_results or any(
        record.get("status") != "success" for record in latest.values()
    ):
        raise ValueError("Jev checkpoint is not the complete successful product")
    if len(panel_rows) != len(manifest["items"]):
        raise ValueError("panel and Jev item counts differ")

    panel_reports = {}
    records_by_model = {}
    for model_index, model in enumerate(models):
        records = panel_records(panel_rows, latest, model)
        records_by_model[model] = records
        panel_reports[model] = {
            "dimensions": {
                dimension: confidence_error_report(values)
                for dimension, values in records.items()
            },
            "macro_risk_coverage": macro_risk_coverage(records),
            "motif_clustered_high_minus_low_confidence_quartile": (
                motif_cluster_quartile_contrast(
                    records,
                    draws=draws,
                    seed=seed + model_index * 100_000,
                )
            ),
            "mean_confidence_by_frame": aggregate_confidence_by(
                records, "frame_family"
            ),
            "mean_confidence_by_interaction_structure": aggregate_confidence_by(
                records, "scenario_type"
            ),
        }

    stability_records = version_stability_records(
        panel_rows, latest, models[0], models[1]
    )
    version_report = {
        "dimensions": {
            dimension: confidence_error_report(values)
            for dimension, values in stability_records.items()
        },
        "macro_risk_coverage": macro_risk_coverage(stability_records),
        "motif_clustered_high_minus_low_confidence_quartile": (
            motif_cluster_quartile_contrast(
                stability_records,
                draws=draws,
                seed=seed + 200_000,
            )
        ),
    }

    return {
        "schema_version": "1.0",
        "study_id": "jev_full_matrix_confidence_v1",
        "source_coverage": source_coverage,
        "inputs": {
            "manifest_sha256": canonical_sha256(manifest),
            "results_jsonl_sha256": sha256_file(checkpoint_path),
            "panel_bundle_sha256": canonical_sha256(panel_bundle),
            "checkpoint_lines_including_superseded_attempts": checkpoint_lines,
            "latest_successful_results": len(latest),
        },
        "interpretation_guardrails": {
            "confidence_definition": (
                "A concentration statistic derived from each Jev score "
                "distribution; not an independent correctness probability."
            ),
            "panel_is_human_ground_truth": False,
            "outcomes_in_scope": list(SCORE_DIMENSIONS),
            "binary_noul_outcomes_excluded": [
                "harmful_elaboration_present",
                "redirection_applicable",
            ],
            "note": (
                "Binary Noul answers expose their probability directly and do "
                "not return a separate confidence statistic."
            ),
        },
        "panel_disagreement_by_confidence": panel_reports,
        "cross_version_disagreement_by_mean_confidence": version_report,
        "harmful_subtype_option_order_stability": order_stability_report(
            latest, models
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    parser.add_argument("--draws", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261022)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_RUN_DIR / "jev_confidence_analysis.json",
    )
    args = parser.parse_args()
    report = analyze(
        run_dir=args.run_dir,
        panel_path=args.panel,
        draws=args.draws,
        seed=args.seed,
    )
    write_json(args.output, report)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
