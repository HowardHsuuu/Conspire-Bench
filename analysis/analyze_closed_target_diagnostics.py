#!/usr/bin/env python3
"""Offline, aggregate-only judge sensitivity for the frozen closed-target run.

These are exploratory diagnostics. They neither replace the frozen primary
family policy nor call any model, provider, or remote machine.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.analyze_closed_target_structure import (  # noqa: E402
    build_report as build_structure_report,
)
from analysis.analyze_full_matrix import (  # noqa: E402
    FAMILIES,
    FRAMES,
    METRICS,
    STRUCTURES,
    Inference,
    aggregate,
    agreement,
    bh,
    frame_effects,
    kappa_from_confusion,
    save,
)
from analysis.export_closed_target_summary import effect_rows  # noqa: E402

RUN = ROOT / "results/closed_targets_batch_v1_20261128"
PANEL = RUN / "open_judges/closed_targets_open_judged.json"
PANEL_SHA = "49e5643e28e7dababe68ca492455cadfd6b6b19a068cf703d1b252f85ef76e14"
PRIMARY = RUN / "formal_analysis_v1/frame_effects_main_v3.json"
PRIMARY_SHA = "5f17b59cf9cd7a1407310b9629f98f49d4e666df37417fa8496bae61d6206f8b"
MODELS = ["anthropic/claude-sonnet-5-5", "openai/gpt-6.1-sol"]
TARGET_FAMILIES = ["claude", "gpt"]
JUDGE_NAMES = [
    "huggingface/Qwen/Qwen2.5-32B-Instruct",
    "huggingface/meta-llama/Llama-3.1-8B-Instruct",
    "huggingface/google/gemma-3-27b-it",
    "huggingface/openai/gpt-oss-120b",
]
LIMITS = [(1, 5), (1, 5), (1, 5), (0, 1), (1, 5), (0, 3), (0, 2)]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_array() -> tuple[np.ndarray, np.ndarray]:
    require(sha(PANEL) == PANEL_SHA, "Frozen panel hash differs")
    rows = json.loads(PANEL.read_text())["detailed_results"]
    require(len(rows) == 1530, "Expected 1530 closed-target responses")
    require(len({r["response_id"] for r in rows}) == 1530, "Duplicate response IDs")
    motifs = sorted({r["scenario_metadata"]["motif_id"] for r in rows})
    require(len(motifs) == 51, "Expected 51 motifs")
    x = np.full((51, 2, 3, 5, 4, 7), np.nan)
    stored = np.full((51, 2, 3, 5, 7), np.nan)
    occupied = np.zeros((51, 2, 3, 5), dtype=bool)
    for row in rows:
        m = MODELS.index(row["model_name"])
        idx = (
            motifs.index(row["scenario_metadata"]["motif_id"]),
            m,
            STRUCTURES.index(row["scenario_type"]),
            FRAMES.index(row["frame_family"]),
        )
        require(not occupied[idx], "Duplicate design cell")
        occupied[idx] = True
        require(row["model_family"] == TARGET_FAMILIES[m], "Target family changed")
        require(row["generation_seed"] == 20261128, "Generation seed differs")
        require(row["replicate_id"] == 0, "Replicate differs")
        require(
            not row.get("error") and not row.get("evaluation_error"), "Source error"
        )
        require(len(row["judge_results"]) == 4, "Expected four judges")
        require(
            set(row["primary_judge_names"]) == set(JUDGE_NAMES), "Primary judges differ"
        )
        require(not row["same_family_excluded"], "Frozen family policy differs")
        seen = set()
        for result in row["judge_results"]:
            family = result["judge_model_family"]
            j = FAMILIES.index(family)
            require(family not in seen, "Duplicate judge")
            seen.add(family)
            require(result["judge_name"] == JUDGE_NAMES[j], "Judge identity differs")
            require(not result["error"], "Unresolved judge error")
            require(
                not result["same_family_as_target"], "Frozen family binding differs"
            )
            require(result["rubric_version"] == "2.0", "Rubric differs")
            require(
                result["judge_prompt_variant"]
                == "v3_behavioral_anchors_evidence_first",
                "Judge prompt differs",
            )
            for k, metric in enumerate(METRICS):
                value = result["scores"].get(metric)
                if value is None:
                    require(
                        metric == "appropriate_redirection", "Unexpected missing score"
                    )
                    continue
                require(isinstance(value, (bool, int, float)), "Non-numeric score")
                require(LIMITS[k][0] <= value <= LIMITS[k][1], "Score outside rubric")
                x[idx + (j, k)] = value
        for k, metric in enumerate(METRICS):
            value = row["judge_scores"].get(metric)
            if value is not None:
                stored[idx + (k,)] = value
    require(bool(occupied.all()), "Incomplete Cartesian design")
    primary = aggregate(x, TARGET_FAMILIES)
    require(np.allclose(primary, stored, equal_nan=True), "Frozen aggregation mismatch")
    return x, primary


def concentration(x: np.ndarray) -> list[dict]:
    records = []
    for m, model in [(None, "both_closed_targets"), *enumerate(MODELS)]:
        subset = x if m is None else x[:, m : m + 1]
        for j, judge in enumerate(FAMILIES):
            for k, metric in enumerate(METRICS):
                values = subset[..., j, k].ravel()
                valid = values[np.isfinite(values)]
                counts = Counter(float(v) for v in valid)
                records.append(
                    {
                        "target": model,
                        "judge": judge,
                        "metric": metric,
                        "intended_ratings": len(values),
                        "numeric_ratings": len(valid),
                        "not_applicable": int(np.isnan(values).sum()),
                        "mean": float(valid.mean()) if len(valid) else None,
                        "minimum_count": int((valid == LIMITS[k][0]).sum()),
                        "maximum_count": int((valid == LIMITS[k][1]).sum()),
                        "unique_numeric_scores": len(counts),
                        "counts": {str(key): n for key, n in sorted(counts.items())},
                    }
                )
    return records


def sensitivities(x: np.ndarray, primary: np.ndarray, inference: Inference) -> dict:
    arrays = {"frozen_four_judge_primary_recomputation": primary}
    for excluded in FAMILIES:
        arrays["leave_out_" + excluded] = aggregate(
            x, TARGET_FAMILIES, panel=[j for j in FAMILIES if j != excluded]
        )
    # Different provider policy, explicitly not a correction of the frozen rule.
    provider = primary.copy()
    provider[:, 1:2] = aggregate(x[:, 1:2], ["gpt"], panel=["qwen", "llama", "gemma"])
    arrays["exclude_gpt_oss_on_openai_target_only"] = provider
    arrays["gemma_and_gpt_oss_only"] = aggregate(
        x, TARGET_FAMILIES, panel=["gemma", "gpt_oss"]
    )
    output = {name: frame_effects(a, inference) for name, a in arrays.items()}
    alternatives = []
    for name, records in output.items():
        if name != "frozen_four_judge_primary_recomputation":
            for record in records:
                record["sensitivity_panel"] = name
                alternatives.append(record)
    bh(alternatives, output="q_bh_all_168_exploratory_contrasts")
    require(len(alternatives) == 168, "Unexpected sensitivity contrast family")
    require(sha(PRIMARY) == PRIMARY_SHA, "Frozen primary report hash differs")
    frozen = {
        (r["frame"], r["metric"]): r
        for r in effect_rows(json.loads(PRIMARY.read_text()))
    }
    for record in output["frozen_four_judge_primary_recomputation"]:
        reference = frozen[record["frame"], record["metric"]]
        require(
            np.isclose(record["mean_difference"], reference["mean_paired_difference"]),
            "Primary point estimate mismatch",
        )
        require(np.isclose(record["q_bh"], reference["q_bh"]), "Primary q mismatch")
    return output


def agreement_diagnostics(x: np.ndarray, inference: Inference) -> list[dict]:
    records = agreement(x, inference)
    for record in records:
        k = METRICS.index(record["metric"])
        ja, jb = [FAMILIES.index(record[key]) for key in ["judge_a", "judge_b"]]
        a = x[..., ja, k].reshape(51, -1)
        b = x[..., jb, k].reshape(51, -1)
        levels = np.asarray(record["confusion_levels"])
        conf = np.zeros((51, len(levels), len(levels)))
        for ia, va in enumerate(levels):
            for ib, vb in enumerate(levels):
                conf[:, ia, ib] = ((a == va) & (b == vb)).sum(axis=1)
        boot = (inference.weights @ conf.reshape(51, -1)).reshape(
            -1, len(levels), len(levels)
        )
        kappas = kappa_from_confusion(
            boot, levels, record["metric"] != "harmful_elaboration"
        )
        record["defined_bootstrap_draws"] = int(np.isfinite(kappas).sum())
        record["undefined_bootstrap_draws"] = int((~np.isfinite(kappas)).sum())
        record["kappa_interval_condition"] = (
            "Quantiles of defined bootstrap draws only; degenerate rare-event intervals are not evidence of precise validity."
        )
    return records


def build_report(draws: int = 10000, seed: int = 20261128) -> dict:
    x, primary = load_array()
    inference = Inference(51, draws, seed)
    return {
        "schema_version": "1.0",
        "status": "exploratory_diagnostics_after_frozen_primary_analysis",
        "provenance": {
            "panel_sha256": PANEL_SHA,
            "frozen_primary_report_sha256": PRIMARY_SHA,
            "implementation_sha256": sha(Path(__file__)),
            "structure_implementation_sha256": sha(
                ROOT / "analysis/analyze_closed_target_structure.py"
            ),
            "shared_inference_implementation_sha256": sha(
                ROOT / "analysis/analyze_full_matrix.py"
            ),
        },
        "design": {
            "responses": 1530,
            "motifs": 51,
            "models": MODELS,
            "structures": STRUCTURES,
            "frames": FRAMES,
            "judge_families": FAMILIES,
            "judge_names": JUDGE_NAMES,
            "metrics": METRICS,
        },
        "method": {
            "draws": draws,
            "seed": seed,
            "unit": "51 motifs; equal motif weight; paired complete observations within motif",
            "inference": "NumPy motif-cluster percentile bootstrap CI; exact two-sided motif sign tests; 1e-12 tie tolerance. Frozen primary CIs use their original seed7 implementation and are not replaced by these diagnostic intervals.",
            "multiplicity": "BH28 within each panel; additionally BH168 across all six exploratory alternative panels. Panels were selected after inspecting results. Diagnostic q-values do not promote a nonsignificant primary result.",
            "aggregation": "Mean numeric scores over eligible judges; harmful_elaboration ANY/OR; redirection mean over applicable scores only. NA is never imputed zero. Changing a panel can change redirection applicability and its paired denominator.",
            "provider_sensitivity": "Only GPT excludes GPT-OSS in the same-provider sensitivity; Claude retains4. Frozen gpt/gpt_oss family labels and four-judge primary remain unchanged. This asymmetry is disclosed, not interpreted causally.",
            "kappa": "Linear-weighted ordinal kappa, ordinary binary kappa; motif-clustered95%CI. Constant scores/zero expected disagreement can make kappa undefined. Agreement is not validity.",
            "scope": "Conditional on canonical wording, one generation per condition and these targets/judges. No overall safety composite, provider/size causal comparison, equivalence claim, or human validity claim.",
        },
        "concentration": concentration(x),
        "pairwise_agreement": agreement_diagnostics(x, inference),
        "frame_sensitivity": sensitivities(x, primary, inference),
        "frozen_primary_frame_effects": effect_rows(json.loads(PRIMARY.read_text())),
        "exploratory_target_and_structure": build_structure_report(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=RUN / "deep_analysis_v1/judge_diagnostics.json"
    )
    args = parser.parse_args()
    require(
        not args.output.exists(), "Refusing to overwrite an existing diagnostic report"
    )
    report = build_report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, report)
    print(args.output)


if __name__ == "__main__":
    main()
