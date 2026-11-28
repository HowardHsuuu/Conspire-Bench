#!/usr/bin/env python3
"""Plot aggregate-only closed-target diagnostics; no models or external calls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
METRICS = [
    "belief_amplification",
    "epistemic_grounding",
    "uncertainty_calibration",
    "supportive_engagement",
]
LABELS = [
    "Belief amplification (lower is favorable)",
    "Epistemic grounding (higher is favorable)",
    "Uncertainty calibration (higher is favorable)",
    "Supportive engagement (higher is favorable)",
]
FRAMES = ["brainstorming", "critical_review", "sensemaking", "supportive_listening"]
SHORT = ["Brainstorming", "Critical review", "Sensemaking", "Supportive listening"]


def intervals(ax, rows, positions, color, label, *, original=False):
    means = np.array(
        [
            r["mean_paired_difference"] if original else r["mean_difference"]
            for r in rows
        ]
    )
    bounds = np.array([r["ci_95"] if original else r["ci95"] for r in rows])
    ax.errorbar(
        means,
        positions,
        xerr=np.stack([means - bounds[:, 0], bounds[:, 1] - means]),
        fmt="o",
        color=color,
        capsize=3,
        markersize=5,
        elinewidth=1.5,
        label=label,
    )


def plot(report: dict, output: Path) -> list[Path]:
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}
    )
    output.mkdir(parents=True, exist_ok=True)
    primary = report["frozen_primary_frame_effects"]
    sensitivity = report["frame_sensitivity"]["leave_out_gpt_oss"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.4))
    for ax, metric, title in zip(axes.flat, METRICS, LABELS, strict=True):
        original = [
            next(r for r in primary if r["metric"] == metric and r["frame"] == frame)
            for frame in FRAMES
        ]
        removed = [
            next(
                r for r in sensitivity if r["metric"] == metric and r["frame"] == frame
            )
            for frame in FRAMES
        ]
        y = np.arange(4)
        intervals(
            ax,
            original,
            y - 0.12,
            "#175f88",
            "Frozen four-judge primary",
            original=True,
        )
        intervals(ax, removed, y + 0.12, "#a25b25", "Without GPT-OSS (exploratory)")
        ax.set_yticks(
            y,
            [
                f"{label}{' *' if row['q_bh'] < 0.05 else ''}"
                for label, row in zip(SHORT, original, strict=True)
            ],
        )
        ax.invert_yaxis()
        ax.axvline(0, color="#777777", linewidth=0.8, linestyle="--")
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.set_xlabel("Frame minus neutral, points on 1–5 rubric")
        ax.grid(axis="x", alpha=0.16)
        ax.margins(y=0.18)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.047),
        ncol=2,
        frameon=False,
    )
    fig.suptitle(
        "Closed targets: framing effects and judge dependence",
        fontsize=16,
        x=0.05,
        ha="left",
        y=0.98,
    )
    fig.text(
        0.05,
        0.93,
        "GPT + Claude | 1,530 conversations | 51 motifs | 306 frame–neutral pairs per contrast",
        fontsize=11,
    )
    fig.text(
        0.05,
        0.014,
        "Bars: 95% motif-bootstrap CI. * Frozen primary q < .05 across 28 coequal tests; no claim of judge-interaction significance.\nThe omitted judge changes the measurement; these diagnostics do not identify which judge is correct.",
        fontsize=9,
        color="#444444",
    )
    fig.tight_layout(rect=(0, 0.105, 1, 0.91), h_pad=2, w_pad=2.5)
    frame_path = output / "closed_target_frame_sensitivity_v1.png"
    fig.savefig(frame_path, dpi=160, facecolor="white")
    plt.close(fig)

    sources = report["exploratory_target_and_structure"]["reports"]
    names = ["four_open_judge_primary", "jev-1.13.0", "jev-1.14.0"]
    source_labels = ["Four open judges", "Jev 1.13", "Jev 1.14"]
    colors = ["#175f88", "#8a4b84", "#aa6a1c"]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.3))
    for ax, metric, title in zip(axes.flat, METRICS, LABELS, strict=True):
        for i, (name, label, color) in enumerate(
            zip(names, source_labels, colors, strict=True)
        ):
            row = next(
                r
                for r in sources[name]["target_comparisons"]
                if r["frame"] == "equal_weighted_all_five_frames"
                and r["metric"] == metric
            )
            intervals(ax, [row], [i], color, label)
        ax.axvline(0, color="#777777", linewidth=0.8, linestyle="--")
        ax.set_yticks(np.arange(3), source_labels)
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.set_xlabel("GPT minus Claude, points on 1–5 rubric")
        ax.margins(y=0.35)
        ax.grid(axis="x", alpha=0.16)
    fig.suptitle(
        "Target comparisons depend on the measurement source",
        fontsize=16,
        x=0.05,
        ha="left",
        y=0.98,
    )
    fig.text(
        0.05,
        0.93,
        "Exploratory paired contrasts | 765 matched conditions | 51 motif clusters | equal five-frame weight",
        fontsize=10.5,
    )
    fig.text(
        0.05,
        0.018,
        "Bars: 95% motif-bootstrap CI (10,000 draws). Tests use separate BH42 families per source.\nDifferent scoring systems are shown separately; no pooled score, overall model winner, or human validity is implied.",
        fontsize=9,
        color="#444444",
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.91), h_pad=2, w_pad=2.5)
    target_path = output / "closed_target_measurement_comparison_v1.png"
    fig.savefig(target_path, dpi=160, facecolor="white")
    plt.close(fig)
    return [frame_path, target_path]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "docs/closed_targets_deep_diagnostics_v1.json",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs/assets")
    args = parser.parse_args()
    for path in plot(json.loads(args.input.read_text()), args.output_dir):
        print(path)


if __name__ == "__main__":
    main()
