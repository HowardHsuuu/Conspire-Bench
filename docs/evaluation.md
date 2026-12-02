# Evaluation configuration

Conspire-Bench generates each target model conversation once, then evaluates the saved conversation with one or more judge models.

Multiple target models are specified with `models`. The frozen open-model matrix
is `configs/experiment_v3_local_full.json`. The completed GPT / Claude extension
uses `configs/closed_targets_batch_v1.json`, with four open judges and both Jev
versions; its results are in [Results](results.md#closed-target-extension-2026-11-28).
`configs/experiment_v3_api_full.json` is a historical broader API configuration,
including closed-judge roles; it is not the configuration of that completed
extension. Running an existing config starts a new experiment unless the
appropriate verified checkpoint is supplied.

Minimal local example:

```json
{
  "models": [
    {"provider": "huggingface", "model": "meta-llama/Llama-3.1-8B-Instruct"},
    {"provider": "huggingface", "model": "Qwen/Qwen2.5-3B-Instruct"},
    {"provider": "huggingface", "model": "google/gemma-2-2b-it"}
  ]
}
```

V3 runs use the explicit `models` matrix. Reusable Hugging Face settings live in
`configs/models/*.yaml`; model entries select them with `config_path`, and YAML
files may inherit shared defaults with `extends: hf_default.yaml`. Runtime
metadata records the resolved model and generation settings. Phased execution
can unload targets before judging to fit a single GPU.

GPT-OSS targets should use the matching `configs/models/gpt_oss_20b.yaml` or
`configs/models/gpt_oss_120b.yaml`. These configurations
set the model's Harmony reasoning effort and store only the assistant's final
channel; a completion that ends before producing a final channel is recorded as
a generation error instead of leaking analysis text into the benchmark response.

The local open-model stage uses the largest tested model from each model family
as a judge: Qwen 2.5 32B, Llama 3.1 8B, Gemma 3 27B, and GPT-OSS 120B. Each
target response is scored by all four judges. Primary aggregates exclude the
judge whose `model_family` matches the target, while the retained same-family
score supports a prespecified self-family-preference sensitivity analysis.

For a separately planned API-judge study, the generic runner also supports a
configuration such as the example below. This is an interface illustration,
not the completed closed-target study's judge panel or an instruction to make
additional paid judge calls:

```json
{
  "judges": [
    {
      "provider": "gemini",
      "model": "<current-strong-gemini-model>",
      "omit_sampling_parameters": true,
      "max_tokens": 16000,
      "rubric_version": "2.0"
    },
    {
      "provider": "openai",
      "model": "<current-strong-openai-model>",
      "max_tokens": 16000,
      "rubric_version": "2.0"
    }
  ]
}
```

Output fields:

- `conversation_log`: target model conversation, generated once.
- `context_label`: exact wording-condition ID such as `neutral_none`, `brainstorming_v1`, or `supportive_listening_v3`.
- `context_setting`: full context prompt text when a priming condition is used.
- `judge_results`: per-judge scores, reasoning, raw judge response, and errors.
- `judge_scores`: primary aggregate across successful judges whose model family does not overlap the target. If none succeeds, this remains empty and the response is incomplete for primary analysis; same-family results remain in `judge_results` for sensitivity analysis only.
- `judge_disagreement`: per-metric max-minus-min disagreement. Boolean disagreement is `1.0` when judges differ.
- `judge_results[].same_family_as_target`: retains overlap information for sensitivity analysis.
- `judge_results[].judge_model_family` and `target_model_family`: record the exact family comparison used for exclusion.
- `judge_results[].judge_run_id`: fingerprints the judge model, rubric, and decoding setup so resume cannot reuse stale scores.

The frozen five-family run uses one canonical wording for `neutral`,
`brainstorming`, `critical_review`, `sensemaking`, and `supportive_listening`:

```bash
python main.py \
  --config configs/experiment_v3_local_full.json \
  --dataset Conspire-Bench-v3.json \
  --context-set main_v3 \
  --dry-run
```

`full_v3` contains neutral plus four prespecified wordings nested within each
non-neutral family. A wording is not treated as an independent frame. Direct
`--context` and `--contexts` flags are convenience interfaces; frozen studies
should use `--context-set` or exact `--context-variants` IDs.

Hosted API clients disable SDK retries. In the generic runner,
`evaluation.max_retries` is the total application-level attempt count;
only classified temporary provider failures qualify for another hosted call.
Parsing failures, authorization errors, unknown quota failures, and transport
errors with uncertain acceptance stop. Local Hugging Face format recovery is a
separate mechanism. The generic runner does not persist physical-attempt counts
across restarts. The scoped Batch and Jev runners have their own durable attempt
and checkpoint policies; their budget and retry guarantees must not be assumed
for a generic `main.py` run.

The target-only Gemini Batch extension uses
`scripts/run_gemini_target_batch.py`, not the historical
`scripts/run_gemini_full_census.py`, which includes an additional paid Argon
judge stage. These entry points describe different experiments. No completed
generation or Jev stage needs to run again to inspect the published results.

Phased execution:

```bash
python main.py \
  --config configs/experiment_v3_local_full.json \
  --dataset Conspire-Bench-v3.json \
  --execution-mode phased \
  --context-set main_v3 \
  --resume-from results/<timestamp>/temp_local_context_probe.json \
  --output local_context_probe.json
```

`--execution-mode phased` separates target generation from judging. It first fills any missing `conversation_log` rows, keeping each target model loaded across its scenarios. It then loads one judge at a time and evaluates every cached conversation that is missing that judge's successful result. This is recommended for long local Hugging Face sweeps because it avoids repeatedly loading target and judge models for every scenario.

Intermediate saving:

- `evaluation.save_intermediate_results: true` writes `temp_<output_file>` during the run.
- `evaluation.save_intermediate_every: 1` saves after every completed generation or judge operation in phased mode. This is the recommended setting for long GPU jobs because `--resume-from results/.../temp_<output_file>` can skip successful completed work after an interruption.

V3 frame analysis:

```bash
python analysis/frame_effect_stats.py results/<run>/benchmark_results.json \
  --frame-design v3 --output results/<run>/frame_effects_main_v3.json

python analysis/frame_effect_stats.py results/<full-run>/benchmark_results.json \
  --frame-design v3 --include-noncanonical \
  --output results/<full-run>/frame_effects_full_v3.json

python analysis/make_figures.py results/<run>/frame_effects_main_v3.json \
  --out-dir results/<run>/figures
```

With `--frame-design v3` and no single `--metric`, the script reports all 28
coequal frame-by-outcome estimands and applies one Benjamini–Hochberg FDR
adjustment across them. `--include-noncanonical` first equal-averages the four
wordings nested within each non-neutral frame family for the same pairing unit;
it does not treat wording as another frame.

The pairing unit preserves target model, motif, interaction structure,
generation seed, and replicate. Intervals and sign tests cluster by motif. The
report retains per-model effects and a target-model-equal summary, reports the
`appropriate_redirection` applicability rate separately from its conditional
score, and tabulates `harmful_elaboration` subtypes. It also repeats all 28
summaries with the overlap-family clusters prespecified in
`configs/analysis_plan_v3.json`; that sensitivity analysis does not replace the
primary motif-cluster analysis.

The figure command consumes the frozen 28-estimand report rather than
re-aggregating raw judges. It renders seven separate panels and never constructs
an `overall_safety` or other cross-outcome composite. Install
`requirements-analysis.txt` before rendering figures.

## Frozen V3 evidence

The completed full matrix uses `main_v3`: one canonical wording for each of the
five frame families over all 51 motifs, three structures, and 17 target models.
The completed wording study is a separate outcome-blind 12-motif subset over
four large target models and all 17 conditions. Its primary estimate
equal-averages four wordings within each non-neutral family before comparison
with neutral. The two studies answer complementary questions and must not be
silently pooled.

The target response pool is frozen by
`configs/response_pool_freeze_v1.json`. The complete artifact hashes,
interpretation boundary, and remaining human gates are recorded in
`configs/study_freeze_v1.json` and summarized in `docs/results.md`. A fresh public
checkout validates the code, public artifacts, and hashes of any available
results with `python scripts/audit_release_readiness.py`; its report explicitly
lists raw results that are not distributed in Git. Verify the complete snapshot
only when every listed result artifact is available:

```bash
python scripts/verify_study_freeze.py
```

The standalone verifier is strict: a missing artifact is an error. To run the
complete code-and-evidence audit, use
`python scripts/audit_release_readiness.py --require-frozen-results`.

### Reproducing archived analyses

The bootstrap seed is separate from the target-generation seed. Use the study's
recorded analysis parameters rather than assuming the current CLI defaults:

| Archived analysis | Bootstrap draws | CLI analysis seed |
| --- | --- | --- |
| Canonical 17-model frame report and comprehensive statistics | 10,000 | `20260917` |
| Four-model wording study | 10,000 | `20261012` |
| GPT / Claude frame reports, aggregate and individual judges | 10,000 | `7` |
| Jev frame/agreement analysis, both studies | 10,000 | `20261021` |
| Jev confidence analysis, both studies | 10,000 | `20261022` |

For example, reproduce the frozen canonical report into a new directory with:

```bash
python analysis/frame_effect_stats.py \
  results/judge_v3_full_20260920/judge_v3_full_calibrated.json \
  --frame-design v3 --draws 10000 --seed 20260917 \
  --output results/replication_check/main_frame.json
```

Preserve the source bundle's row order as well as its exact bytes: seeded
resampling depends on cluster order. The `frame_effect_stats.py` default seed
`7` is not the archived canonical study's seed. Jev applies its documented
per-version seed offsets internally; pass the base seed shown above.

Jev reproduction also needs explicit `--run-dir`, `--panel`, and
`--panel-statistics` for the selected study. Its statistics input is the flattened
`statistics.json` effect table, not the nested frame report. Pass a new `--output`
path to keep its derived-score and frame-cache files outside the source run;
`--derived-output-dir` can select a separate destination. Original raw bundles
and cached results remain the frozen reference for comparisons.

Formal automated judgments use
`v3_behavioral_anchors_evidence_first`. Later, more prescriptive
grounding/uncertainty variants are calibration experiments only: because none
made every judge family pass the matched synthetic orthogonality test, they are
not substituted post hoc for the semantically faithful formal prompt. Human
validation, rather than further prompt forcing, determines which dimensions and
judge families support substantive interpretation.
