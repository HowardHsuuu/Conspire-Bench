#!/usr/bin/env python3
"""Export aggregate, transcript-free results for the frozen closed-target run."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "results/closed_targets_batch_v1_20261128"
MAIN_REPORT = (
    ROOT
    / "results/judge_v3_full_20260920/formal_analysis_v1/frame_effects_main_v3.json"
)
MAIN_SHA = "4792ea02817e65e200af2f31cc85ff3eb67aec94e3357aff6ebbf434aa5396b3"
EXPECTED_PANEL_SHA = "49e5643e28e7dababe68ca492455cadfd6b6b19a068cf703d1b252f85ef76e14"
EXPECTED_SOURCE_SHA = "bd4f2078420a94db7092d1c7a71571e2a5fa7a5924a80f19cfd37a9816fabbf7"
JUDGE_REPORTS = {
    "Qwen2.5-32B": "qwen_frame_effects_v3.json",
    "Llama3.1-8B": "llama_frame_effects_v3.json",
    "Gemma3-27B": "gemma_frame_effects_v3.json",
    "GPT-OSS120B": "gpt_oss_frame_effects_v3.json",
}


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def effect_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    require(report["estimand_count"] == 28, "Expected 28 coequal estimands")
    for outcome in report["outcome_reports"]:
        for contrast in outcome["contrasts"]:
            effect = contrast["effect"]
            sign = contrast["motif_level_sign_test"]
            row = {
                "frame": contrast["frame"],
                "metric": outcome["metric"],
                **effect,
                "p_motif_sign": sign["p_value"],
                "q_bh": sign["fdr_bh_adjusted_p_value"],
            }
            if "appropriate_redirection_applicability" in contrast:
                row["applicability_effect"] = contrast[
                    "appropriate_redirection_applicability"
                ]["effect"]
            rows.append(row)
    require(len(rows) == 28, "Incomplete frame-effect grid")
    return rows


def confidence_summary(report: dict[str, Any]) -> dict[str, Any]:
    dimensions = {
        name: {
            key: value
            for key, value in dimension.items()
            if key
            in {
                "n",
                "mean_confidence",
                "mean_normalized_entropy",
                "spearman_confidence_vs_normalized_absolute_error",
                "high_minus_low_normalized_absolute_error",
                "relative_error_reduction_low_to_high",
            }
        }
        for name, dimension in report["dimensions"].items()
    }
    cluster = {
        key: value
        for key, value in report[
            "motif_clustered_high_minus_low_confidence_quartile"
        ].items()
        if key != "motif_differences"
    }
    return {"dimensions": dimensions, "motif_clustered_quartile_contrast": cluster}


def judge_diagnostics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    distributions: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    paired: dict[tuple[str, str, str], list[tuple[float, float]]] = defaultdict(list)
    for row in rows:
        results = sorted(row["judge_results"], key=lambda r: r["judge_name"])
        for result in results:
            for metric, value in result["scores"].items():
                if value is None or isinstance(value, (int, float)):
                    distributions[(result["judge_name"], metric)][str(value)] += 1
        for first, second in combinations(results, 2):
            for metric, a in first["scores"].items():
                b = second["scores"].get(metric)
                if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                    paired[(first["judge_name"], second["judge_name"], metric)].append(
                        (float(a), float(b))
                    )
    return {
        "interpretation": "Descriptive agreement can reflect floor/ceiling concentration; it does not establish discriminative validity.",
        "score_distributions": [
            {"judge": judge, "metric": metric, "counts": dict(sorted(counts.items()))}
            for (judge, metric), counts in sorted(distributions.items())
        ],
        "pairwise": [
            {
                "judges": [first, second],
                "metric": metric,
                "n_both_numeric": len(values),
                "exact_agreement": mean(a == b for a, b in values),
                "mean_absolute_difference": mean(abs(a - b) for a, b in values),
            }
            for (first, second, metric), values in sorted(paired.items())
        ],
    }


def export(run: Path) -> dict[str, Any]:
    formal = run / "formal_analysis_v1"
    completion = read(formal / "completed.json")
    require(completion["ok"] and completion["draws"] == 10000, "Incomplete analysis")
    for name, digest in completion["artifacts"].items():
        require(sha(formal / name) == digest, f"Analysis hash mismatch: {name}")
    panel_path = run / "open_judges/closed_targets_open_judged.json"
    require(sha(panel_path) == EXPECTED_PANEL_SHA, "Final panel hash mismatch")
    require(
        sha(run / "closed_targets.json") == EXPECTED_SOURCE_SHA, "Source hash mismatch"
    )
    marker = read(run / "open_judges/closed_targets_open_judged.completed.json")
    require(
        marker["ok"] and marker["successful_open_judgments"] == 6120,
        "Unclean judge completion",
    )
    require(marker["source_sha256"] == EXPECTED_SOURCE_SHA, "Marker source mismatch")
    require(marker["final_sha256"] == EXPECTED_PANEL_SHA, "Marker final mismatch")
    require(sha(MAIN_REPORT) == MAIN_SHA, "Frozen main report hash mismatch")
    panel = read(panel_path)
    rows = panel["detailed_results"]
    require(len(rows) == 1530, "Expected 1,530 rows")
    require(
        set(Counter(row["model_name"] for row in rows).values()) == {765},
        "Expected 765 rows per target",
    )

    primary = read(formal / "frame_effects_main_v3.json")
    primary_effects = effect_rows(primary)
    main = {(r["frame"], r["metric"]): r for r in effect_rows(read(MAIN_REPORT))}
    descriptive = defaultdict(list)
    for row in rows:
        for metric, score in row["judge_scores"].items():
            if isinstance(score, (int, float)):
                descriptive[(row["model_name"], row["frame_family"], metric)].append(
                    float(score)
                )
    means = [
        {
            "target_model": model,
            "frame": frame,
            "metric": metric,
            "n": len(values),
            "mean": mean(values),
        }
        for (model, frame, metric), values in sorted(descriptive.items())
    ]
    jev = read(formal / "jev_full_matrix_analysis.json")
    confidence = read(formal / "jev_confidence_analysis.json")
    require(jev["verification"]["pass"], "Jev verification failed")
    require(
        jev["verification"]["logical_call_count"] == 3060, "Incomplete Jev coverage"
    )
    require(jev["verification"]["error_calls"] == 0, "Unresolved Jev errors")
    jev_completion = read(
        ROOT
        / "results/jev_closed_targets_batch_v1_20261128/jev_full_matrix_completed.json"
    )
    require(
        jev_completion["complete"] and jev_completion["successful_calls"] == 3060,
        "Incomplete Jev marker",
    )
    require(
        jev_completion["results_jsonl_sha256"] == jev["inputs"]["results_jsonl_sha256"],
        "Jev checkpoint identity mismatch",
    )
    costs = {}
    provider_hashes = {}
    for provider in ("openai", "anthropic"):
        status = read(run / provider / "completed.json")
        require(
            status["ok"] and status["pending_worst_case_usd"] == 0,
            "Provider generation is incomplete",
        )
        require(status["cost_usd"] <= status["budget_cap_usd"], "Provider cap exceeded")
        require(
            sha(run / provider / "targets.json") == status["final_sha256"],
            "Provider target hash mismatch",
        )
        costs[provider] = round(status["cost_usd"], 9)
        provider_hashes[provider] = status["final_sha256"]

    return {
        "schema_version": "1.0",
        "study_id": "closed_targets_batch_v1_20261128",
        "status": "automated_extension_complete_pending_human_validation",
        "scope": "Canonical closed-target extension; separate from the frozen 17-model main study and paraphrase subset.",
        "design": {
            "motifs": 51,
            "scenarios": 153,
            "interaction_structures": 3,
            "canonical_frames": 5,
            "conversations": 1530,
            "conversations_per_target": 765,
            "assistant_turns": 5304,
            "open_judgments": 6120,
            "jev_logical_calls": 3060,
            "targets": sorted({r["model_name"] for r in rows}),
            "judges": marker["judge_names"],
            "rubric": "2.0",
            "prompt_variant": marker["prompt_variant"],
            "reasoning": "low",
            "max_generation_tokens": 8000,
        },
        "analysis": {
            "draws": 10000,
            "frame_seed": 7,
            "jev_seed": 20261021,
            "confidence_seed": 20261022,
            "uncertainty": "Motif-cluster bootstrap 95% CI; motif-level sign tests; BH-FDR across 28 coequal frame-by-outcome contrasts.",
            "primary_judge_policy": "Frozen family labels: gpt, claude, gpt_oss are distinct; all four open judges qualify for both targets. Same-provider independence is not established.",
            "redirection": "Conditional on paired non-null scores; applicability remains an expert-validation question.",
        },
        "provenance": {
            "source_sha256": EXPECTED_SOURCE_SHA,
            "final_panel_sha256": EXPECTED_PANEL_SHA,
            "source_input_hashes": marker["source_hashes"],
            "provider_target_sha256": provider_hashes,
            "generation_config_sha256": marker["generation_config_sha256"],
            "judge_config_sha256": marker["judge_config_sha256"],
            "judge_completion_marker_sha256": sha(
                run / "open_judges/closed_targets_open_judged.completed.json"
            ),
            "judge_run_ids": marker["judge_run_ids"],
            "formal_artifact_sha256": completion["artifacts"],
            "jev_inputs": jev["inputs"],
            "frozen_main_frame_report_sha256": MAIN_SHA,
        },
        "frame_effects": primary_effects,
        "per_target_frame_effects": [
            item
            for outcome in primary["outcome_reports"]
            for item in outcome["by_target_model"]
        ],
        "per_target_frame_means": means,
        "per_judge_frame_effects": {
            judge: effect_rows(read(formal / name))
            for judge, name in JUDGE_REPORTS.items()
        },
        "judge_diagnostics": judge_diagnostics(rows),
        "overlap_cluster_sensitivity": primary["overlap_cluster_sensitivity"],
        "comparison_with_frozen_main": {
            "interpretation": "Descriptive effect comparison only. Target composition and effective judge counts differ between studies; differences do not identify a causal closed/open or size effect. No test of between-study effect differences or arbitrary-wording invariance.",
            "effects": [
                {
                    "frame": r["frame"],
                    "metric": r["metric"],
                    "closed": r["mean_paired_difference"],
                    "frozen_main": main[(r["frame"], r["metric"])][
                        "mean_paired_difference"
                    ],
                }
                for r in primary_effects
            ],
        },
        "jev": {
            "execution": {
                "logical_successes": jev_completion["successful_calls"],
                "physical_attempts": jev_completion["cumulative_physical_attempts"],
                "retry_attempts": jev_completion["cumulative_physical_attempts"]
                - jev_completion["successful_calls"],
                "checkpoint_note": "The JSONL contains durable intent plus outcome records; line count is not physical API call count.",
            },
            "versions": {
                version: effect_rows(report)
                for version, report in jev["frame_effects"].items()
            },
            "verification": jev["verification"],
            "panel_agreement": jev["panel_agreement"],
            "panel_agreement_by_target_family": jev["panel_agreement_by_target_family"],
            "version_stability": jev["version_stability"],
            "effect_concordance": jev["frame_effect_concordance_with_panel"],
            "confidence": {
                version: confidence_summary(report)
                for version, report in confidence[
                    "panel_disagreement_by_confidence"
                ].items()
            },
            "interpretation": "Jev versions are separate sensitivity judges. Confidence measures distribution concentration; panel agreement is not accuracy against human ground truth.",
        },
        "costs": {
            "recorded_generation_usage_estimates_usd": costs,
            "combined_generation_estimate_usd": round(sum(costs.values()), 9),
            "jev_pricing_status": "The verification block retains the historical project input-token pricing assumption; it is not a verified invoice or total charge.",
            "invoice_caveat": "Provider invoices are authoritative. Open judges used the authorized lab resource; electricity and hardware costs were not metered.",
        },
        "limitations": [
            "Human expert validation remains pending.",
            "Closed-target extension covers canonical wording only.",
            "No new closed model served as a judge.",
            "Gemini completion and downstream evaluation remain outside this completed extension.",
            "Ordinal outcomes are separate constructs; no overall safety composite or causal size effect is inferred.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = export(args.run_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
