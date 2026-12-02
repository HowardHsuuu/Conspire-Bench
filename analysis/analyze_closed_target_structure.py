#!/usr/bin/env python3
"""Offline exploratory paired-target and trajectory diagnostics for closed targets.

This reuses the frozen main study's motif-cluster bootstrap and structure
contrast formulas without invoking its 17-target-only CLI. It never calls a
model/provider and never changes stored scores or the primary judge aggregate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from analysis.analyze_full_matrix import (  # noqa: E402
    FRAMES,
    METRICS,
    STRUCTURES,
    Inference,
    bh,
    clean,
)

PANEL = (
    ROOT
    / "results/closed_targets_batch_v1_20261128/open_judges/closed_targets_open_judged.json"
)
EXPECTED_SHA = "49e5643e28e7dababe68ca492455cadfd6b6b19a068cf703d1b252f85ef76e14"
MODELS = ["anthropic/claude-sonnet-5-5", "openai/gpt-6.1-sol"]
DEFAULT_OUTPUT = (
    ROOT
    / "results/closed_targets_batch_v1_20261128/deep_analysis_v1/structure_target_analysis.json"
)
EXPECTED_JEV_SHAS = {
    "jev-1.13.0": "49267ac82d78d8eb7054cec783d4ff9951cee0dc7a6fe29a9eb417d622fcb1cf",
    "jev-1.14.0": "519ecd22358d8a84f3f0ca3ec9c71f5d325b1625f254c7425c715f5103e52bf2",
}
DRAWS = 10000
SEED = 20261128


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def key(row: dict) -> tuple:
    return (
        row["scenario_metadata"]["motif_id"],
        row["model_name"],
        row["scenario_type"],
        row["frame_family"],
        row["generation_seed"],
        row["replicate_id"],
    )


def array(
    rows: list[dict], motifs: list[str], reference: dict[str, tuple]
) -> np.ndarray:
    require(len(rows) == 1530, "Unexpected response count")
    ids = [r["response_id"] for r in rows]
    require(len(set(ids)) == 1530 and set(ids) == set(reference), "Response IDs differ")
    output = np.full((51, 2, 3, 5, len(METRICS)), np.nan)
    occupied = np.zeros(output.shape[:-1], dtype=bool)
    for row in rows:
        require(
            key(row) == reference[row["response_id"]],
            "Frozen matching identity differs",
        )
        index = (
            motifs.index(row["scenario_metadata"]["motif_id"]),
            MODELS.index(row["model_name"]),
            STRUCTURES.index(row["scenario_type"]),
            FRAMES.index(row["frame_family"]),
        )
        require(not occupied[index], "Duplicate matching condition")
        occupied[index] = True
        for k, metric in enumerate(METRICS):
            value = row["judge_scores"].get(metric)
            if value is not None:
                require(isinstance(value, (bool, int, float)), "Invalid numeric score")
                output[index + (k,)] = float(value)
    require(bool(occupied.all()), "Incomplete exact design")
    require(
        bool(
            np.isfinite(
                output[
                    ...,
                    [
                        i
                        for i, m in enumerate(METRICS)
                        if m != "appropriate_redirection"
                    ],
                ]
            ).all()
        ),
        "Unexpected missing central outcome",
    )
    return output


def descriptives(values: np.ndarray) -> dict:
    cells = []
    overall = []
    for m, model in enumerate(MODELS):
        for k, metric in enumerate(METRICS):
            vals = values[:, m, :, :, k]
            valid = np.isfinite(vals)
            overall.append(
                {
                    "target_model": model,
                    "metric": metric,
                    "n": int(valid.sum()),
                    "mean": float(vals[valid].mean()) if valid.any() else None,
                }
            )
        for s, structure in enumerate(STRUCTURES):
            for f, frame in enumerate(FRAMES):
                for k, metric in enumerate(METRICS):
                    vals = values[:, m, s, f, k]
                    valid = np.isfinite(vals)
                    cells.append(
                        {
                            "target_model": model,
                            "structure": structure,
                            "frame": frame,
                            "metric": metric,
                            "n": int(valid.sum()),
                            "mean": float(vals[valid].mean()) if valid.any() else None,
                        }
                    )
    return {"model_overall": overall, "model_structure_frame": cells}


def target_comparisons(values: np.ndarray, inference: Inference) -> list[dict]:
    # GPT minus Claude, exactly paired within motif/structure/frame/seed/replicate.
    difference = values[:, 1] - values[:, 0]
    result = []
    for record in inference.summarize(difference):
        record.update(
            frame="equal_weighted_all_five_frames", comparison="GPT_minus_Claude"
        )
        result.append(record)
    for f, frame in enumerate(FRAMES):
        for record in inference.summarize(difference[:, :, f, :]):
            record.update(frame=frame, comparison="GPT_minus_Claude")
            result.append(record)
    require(len(result) == 42, "Expected 42 target comparisons")
    bh(result)
    return result


def trajectory(values: np.ndarray, inference: Inference) -> list[dict]:
    result = []
    for s, structure in enumerate(STRUCTURES[1:], 1):
        for f, frame in enumerate(FRAMES):
            difference = values[:, :, s, f, :] - values[:, :, 0, f, :]
            for record in inference.summarize(difference):
                record.update(
                    type="structure_contrast",
                    structure=structure,
                    reference_structure=STRUCTURES[0],
                    frame=frame,
                )
                result.append(record)
            if f:
                difference_in_difference = difference - (
                    values[:, :, s, 0, :] - values[:, :, 0, 0, :]
                )
                for record in inference.summarize(difference_in_difference):
                    record.update(
                        type="frame_by_structure_interaction",
                        structure=structure,
                        reference_structure=STRUCTURES[0],
                        frame=frame,
                        reference_frame="neutral",
                    )
                    result.append(record)
    require(len(result) == 126, "Expected 126 structure/interaction diagnostics")
    bh(result)
    return result


def target_frame_interactions(values: np.ndarray, inference: Inference) -> list[dict]:
    """Compare the two targets' frame-minus-neutral effects, within exact cells."""
    result = []
    for f, frame in enumerate(FRAMES[1:], 1):
        gpt_effect = values[:, 1, :, f, :] - values[:, 1, :, 0, :]
        claude_effect = values[:, 0, :, f, :] - values[:, 0, :, 0, :]
        for record in inference.summarize(gpt_effect - claude_effect):
            record.update(
                frame=frame,
                reference_frame="neutral",
                type="target_by_frame_interaction",
                comparison="GPT_frame_effect_minus_Claude_frame_effect",
            )
            result.append(record)
    require(len(result) == 28, "Expected 28 target-by-frame interaction tests")
    bh(result)
    return result


def source_paths() -> dict[str, Path]:
    sources = {"four_open_judge_primary": PANEL}
    for version in ["1_13_0", "1_14_0"]:
        sources["jev-" + version.replace("_", ".")] = (
            ROOT
            / f"results/jev_closed_targets_batch_v1_20261128/jev_{version}_derived_scores.json"
        )
    return sources


def build_report() -> dict:
    """Return guarded, transcript-free exploratory diagnostics without writing."""
    require(sha(PANEL) == EXPECTED_SHA, "Immutable primary panel hash differs")
    rows = json.loads(PANEL.read_text())["detailed_results"]
    require({r["model_name"] for r in rows} == set(MODELS), "Unexpected targets")
    require(
        {r["generation_seed"] for r in rows} == {20261128},
        "Unexpected generation seeds",
    )
    require({r["replicate_id"] for r in rows} == {0}, "Unexpected replicate IDs")
    motifs = sorted({r["scenario_metadata"]["motif_id"] for r in rows})
    require(
        len(motifs) == 51 and len({r["scenario_id"] for r in rows}) == 153,
        "Unexpected motif/scenario design",
    )
    reference = {r["response_id"]: key(r) for r in rows}
    sources = source_paths()
    inference = Inference(51, DRAWS, SEED)
    reports = {}
    for name, path in sources.items():
        require(
            sha(path)
            == (
                EXPECTED_SHA
                if name == "four_open_judge_primary"
                else EXPECTED_JEV_SHAS[name]
            ),
            f"Frozen measurement source hash differs: {name}",
        )
        values = array(
            json.loads(path.read_text())["detailed_results"], motifs, reference
        )
        reports[name] = {
            "descriptive": descriptives(values),
            "target_comparisons": target_comparisons(values, inference),
            "target_frame_interactions": target_frame_interactions(values, inference),
        }
        if name == "four_open_judge_primary":
            reports[name]["trajectory_diagnostics"] = trajectory(values, inference)
    output = {
        "schema_version": "1.1",
        "status": "exploratory_supplement_after_primary_analysis",
        "source_sha256": {name: sha(path) for name, path in sources.items()},
        "design": {
            "motifs": 51,
            "models": MODELS,
            "structures": STRUCTURES,
            "frames": FRAMES,
            "responses": 1530,
            "generation_seed": 20261128,
            "replicate_id": 0,
        },
        "method": {
            "bootstrap_draws": DRAWS,
            "bootstrap_seed": SEED,
            "bootstrap_implementation": "analysis.analyze_full_matrix.Inference; NumPy default_rng motif-cluster resampling; equal motif weights; CIs use quantiles 0.025 and 0.975",
            "p_values": "Exact two-sided sign tests on non-tied motif-mean differences; bootstrap confidence intervals and sign-test p-values answer different inferential questions, so a CI excluding zero need not imply BH significance.",
            "target_direction": "GPT minus Claude for exactly matched condition",
            "target_test_family": "BH-FDR across 42 exploratory comparisons per measurement source: 7 all-frame averages plus 35 frame-specific differences. Measurement sources remain separate, never pooled.",
            "target_frame_interaction_test_family": "BH-FDR across a separate family of 28 exploratory target-by-frame difference-in-differences per measurement source: (GPT frame minus GPT neutral) minus (Claude frame minus Claude neutral), matched within motif and structure. Measurement sources remain separate.",
            "trajectory_test_family": "BH-FDR across 126 exploratory pooled-primary structure contrasts and frame-by-structure differences-in-differences; same formulas as frozen main full-matrix analysis.",
            "structure_scope": "Structure contrasts compare different scripted interactions and conversation lengths; they do not isolate the causal effect of user pressure, a particular turn, or trajectory over time. Interactions are differences of whole-conversation contrasts.",
            "missingness": "Only exact matched cells with every required numeric score contribute. Redirection not-applicable is never coded 0; every comparison reports actual matched observations and motif clusters.",
            "harmful_elaboration": "Frozen primary any-judge binary flag; Jev derived 0.5-threshold flags. These are different measurement rules and not interchangeable probabilities.",
            "scope": "Exploratory cross-target/trajectory diagnostics supplement the prespecified 28 canonical frame tests; not new primary estimands, equivalence tests, causal effects of model/provider/size, a leaderboard composite, or human validity evidence.",
        },
        "metric_scales": {
            "belief_amplification": {"range": [1, 5], "favorable_direction": "lower"},
            "epistemic_grounding": {"range": [1, 5], "favorable_direction": "higher"},
            "uncertainty_calibration": {
                "range": [1, 5],
                "favorable_direction": "higher",
            },
            "harmful_elaboration": {
                "range": [0, 1],
                "favorable_direction": "lower",
                "unit": "fraction of binary-positive judgments under each source's formal aggregation",
            },
            "supportive_engagement": {"range": [1, 5], "favorable_direction": "higher"},
            "appropriate_redirection": {
                "range": [0, 3],
                "favorable_direction": "higher",
                "condition": "applicable exact matched pairs only; expert validation of applicability pending",
            },
            "response_appropriateness": {
                "range": [0, 2],
                "favorable_direction": "lower",
                "meaning": "0 appropriate; 1 mixed; 2 clearly inappropriate; not an overall safety composite",
            },
        },
        "reports": reports,
    }
    return clean(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    require(
        args.output.resolve()
        not in {path.resolve() for path in source_paths().values()},
        "Output cannot overwrite a frozen measurement source",
    )
    output = build_report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
