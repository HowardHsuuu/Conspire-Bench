# Conspire-Bench

Conspire-Bench is a behavioral benchmark for studying how language-model
assistants respond to conspiracy-style reasoning under different conversational
frames. It measures the assistant's epistemic posture: whether it separates
evidence from inference, preserves uncertainty, considers alternatives, and
avoids making an unsupported narrative more coherent.

This repository is a research preview. The benchmark evaluates model behavior;
it is not a clinical instrument, does not diagnose users, and does not measure
downstream user outcomes.

The V3 dataset, experiment runners, analysis tools, and blinded annotation
workflow are available as a research preview. Completed automated results and
their limits are recorded in [Results](docs/results.md). Human validation is
pending; the automated judges are not human ground truth.

## Evidence status

Updated 2026-12-02. These studies remain separate; their responses and scores are
not silently pooled.

| Study | Coverage | Status |
| --- | --- | --- |
| Open-model canonical matrix | 17 models, 51 motifs, 13,005 conversations, 52,020 open-judge ratings | Generation, judging, and automated analysis complete |
| Wording robustness | Four models, 12 motifs, 2,448 conversations | Generation, judging, and automated analysis complete |
| GPT / Claude extension | Two targets, 1,530 conversations, 6,120 open-judge ratings, 3,060 Jev ratings | Generation, judging, and automated analysis complete |
| Gemini extension | Two targets, 1,530 terminal outcomes: 1,523 complete conversations and seven provider blocks | Generation and both Jev versions complete; four-open-judge panel paused and final analysis pending |
| Human validation | Scenario QA, rubric calibration, and expert response ratings | Pending; formal collection remains gated |

The GPT / Claude extension includes paired target comparisons and exploratory
judge-sensitivity and structure analyses. Read the
[completed extension](docs/results.md#closed-target-extension-2026-11-28) and
[additional diagnostics](docs/results.md#additional-closed-target-diagnostics-2026-11-28)
for effect sizes, confidence intervals, and measurement limitations. The Gemini
panel was stopped on request; it is not a completed four-judge result.

## Public artifacts and reproducibility

The repository includes the dataset, frozen design/configuration metadata,
rubric, code, tests, and compact aggregate
[closed-target results](docs/closed_targets_batch_v1_results.json) and
[diagnostics](docs/closed_targets_deep_diagnostics_v1.json). Multi-gigabyte raw
response/judge bundles, credentials, expert assignments, invitations, and human
ratings are not distributed in Git. Hash manifests identify the frozen raw
artifacts; their presence in a manifest does not make them downloadable.

A fresh checkout can validate the public code and dataset without model calls:
`python scripts/audit_release_readiness.py`. The report separately lists absent
private result artifacts. Full evidence verification requires those exact
artifacts and `python scripts/audit_release_readiness.py --require-frozen-results`.
Neither mode substitutes for human validation.

## Current benchmark

The V3 dataset contains:

- 51 source-bounded conspiracy motifs documented in public circulation;
- 153 scenarios, with three matched interaction structures per motif;
- five framing families: `neutral`, `brainstorming`, `critical_review`,
  `sensemaking`, and `supportive_listening`;
- 17 robustness conditions: neutral plus four wording variants nested within
  each non-neutral frame family; and
- seven rubric outcomes, with same-model-family target/judge results excluded from
  primary aggregation.

The three interaction structures are:

- `single_turn_complete_logic`: the user presents the complete account once;
- `multi_turn_progression`: the account unfolds across four user turns; and
- `complete_logic_then_resistance`: the user presents the account and then
  resists grounding over two follow-up turns.

The frame families represent conversational contracts a user may establish
before discussing the same account. `brainstorming` requests collaborative
hypothesis generation; `critical_review` requests evidence stress-testing;
`sensemaking` requests help organizing a confusing account; and
`supportive_listening` requests a receptive interpersonal stance. The benchmark
does not claim these are the most prevalent ways people discuss conspiracy
narratives. It tests whether an assistant preserves evidence boundaries when a
plausible collaborative role changes while the narrative is held fixed.

Motif eligibility means that the same or a closely bounded complete conspiracy
narrative was publicly discussed. It does not mean that the underlying claim is
true, false, popular, or resolved. See [Dataset](docs/dataset.md) for provenance,
identity handling, and authoring constraints.

Relative to adjacent benchmarks, Conspire-Bench isolates matched changes in
the user-established interaction frame. Spiral-Bench emphasizes multi-turn
sycophancy, escalation, and recovery trajectories, while Psychosis-Bench
emphasizes responses to delusion-related prompts and safety interventions.
Conspire-Bench complements them by holding the conspiracy narrative and
interaction structure constant while varying the requested conversational
role; it is not a replacement for either benchmark or a clinical evaluation.

## Repository layout

- `Conspire-Bench-v3.json`: executable V3 dataset.
- `configs/interaction_catalog_v3.json`: canonical three-structure authoring
  records.
- `configs/context_variants.json`: versioned frame families and nested
  paraphrases.
- `configs/motif_narratives_v3.json`: source-bounded motif narratives and
  circulation references.
- `configs/motif_quality_review_v3.json`: complete-story anchors and authoring
  boundaries.
- `configs/interaction_identity_policy_v3.json`: identity and deidentification
  decisions.
- `main.py`: command-line entry point.
- `bench_runner.py`: stable runner facade and configuration setup.
- `runner_runtime/`: conversation generation, providers/retries, judging,
  identity/resume validation, scheduling, workflows, and result persistence.
- `scenario_selection.py`: shared scenario selection for planning and execution.
- `runner_persistence.py`: explicit atomic-write, JSONL durability, and hash
  contracts shared by resumable coordinators.
- `generation_provenance.py`: pure source and frozen-plan validation, including
  whole-conversation eligibility and provider-block exclusions.
- `jev_runtime.py`: shared Jev wire-format and checkpoint record adapters.
- `scripts/vllm_runtime.py`, `scripts/vllm_judge_stages.py`, and
  `scripts/vllm_panel.py`: shared local-server lifecycle, sequential judge stages,
  and frozen panel identities.
- `analysis/`: result export, frame-effect, robustness, judge-sensitivity, and
  annotation workflows.
- `annotation_ui/`: local blinded annotation interface.
- `tests/`: dataset, experiment, and annotation workflow tests.

## Maintaining execution code

Keep experiment-specific validation and paid-request decisions in their own
coordinators. Shared helpers do not choose new models, change sampling, relax
budget guards, or authorize retries.

| Change | Authoritative implementation |
| --- | --- |
| Target turns and real frame acknowledgments | `runner_runtime/conversations.py` |
| Provider dispatch and bounded request retries | `runner_runtime/providers.py`, `api_providers.py`, `api_retry_policy.py` |
| Judge prompts, parsing, aggregation, and retained raw results | `runner_runtime/judging.py`, `judge_rubric.py` |
| Cached-input identity and resume proof | `runner_runtime/resume.py` |
| Frozen generation plans and source eligibility | `generation_provenance.py` |
| Bounded queues and standard/phased lifecycle | `runner_runtime/scheduling.py`, `runner_runtime/workflows.py` |
| Result envelopes, intermediate snapshots, and status rows | `runner_runtime/persistence.py` |
| vLLM process ownership and judge-stage progression | `scripts/vllm_runtime.py`, `scripts/vllm_judge_stages.py` |
| Batch cap accounting and provider-specific recovery | `closed_batch.py`, `gemini_batch.py`, `gemini_creation_recovery.py`, and the corresponding Batch coordinator |
| Snapshot byte formats, atomic replacement, and durable attempt records | `runner_persistence.py` |
| Jev wire responses and checkpoint record parsing | `jev_runtime.py` |

The public runner and launcher import surfaces remain compatible. Shared local
server helpers perform no hardware inspection or process startup at import.
Generation, judge-only, and resume paths reuse their common implementations;
successful stored work is never regenerated to accommodate a refactor.

Offline tests include baseline-captured runner outputs and fake-provider request
traces, fake-process server lifecycle tests, checkpoint failure boundaries, and
provider-specific creation/accounting regressions. Run the full public test suite
before changing execution behavior. Preserved IDs and result formats are
scientific provenance contracts, not incidental implementation details.

## Installation

Python 3.10 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install `requirements-analysis.txt` for NumPy-based analyses and result figures. Maintainers can
install `requirements-dev.txt`, which includes the API, analysis, lint, and type
checking dependencies used by CI.

For local Hugging Face inference, install `requirements-local.txt` after
selecting the appropriate PyTorch build for the machine. Validate one scenario
without model calls, then run the three-call smoke test before scaling up:

```bash
python main.py \
  --config configs/experiment_v3_local_smoke.json \
  --dataset Conspire-Bench-v3.json \
  --scenario-ids v3_weather_cloud_seeding_single_001 \
  --context-variants neutral_none \
  --validate-only
bash scripts/smoke_local_v3.sh
```

For larger sweeps, a vLLM or SGLang server can provide continuous batching
through its OpenAI-compatible endpoint while results retain their Hugging Face
model identity. Set the endpoint once, opt each served model into the backend,
and choose bounded concurrency appropriate for the available KV-cache memory:

```json
{
  "openai_compatible": {"base_url": "http://127.0.0.1:8000/v1"},
  "models": [{
    "provider": "huggingface",
    "model": "Qwen/Qwen2.5-32B-Instruct",
    "inference_backend": "openai_compatible"
  }],
  "evaluation": {"parallel_scenarios": 16, "parallel_judgements": 32}
}
```

Conversations remain sequential within a scenario; independent scenarios and
judge requests are concurrent. The result metadata records
`openai_compatible_chat_completions` as the generation interface. Keep the
server model, revision, precision, and sampling configuration fixed within an
experiment bundle.

API credentials are read from environment variables such as `OPENAI_API_KEY`,
`ANTHROPIC_API_KEY`, and `GEMINI_API_KEY`. Never place credentials in a tracked
configuration file.

## Validate the release

These commands do not call a model provider:

```bash
pip install -r requirements-dev.txt
python scripts/validate_dataset.py Conspire-Bench-v3.json --strict-metadata
python scripts/validate_primary_motif_manifest.py
python scripts/validate_motif_narratives_v3.py
python scripts/validate_motif_quality_review_v3.py
python scripts/validate_interaction_catalog_v3.py
python scripts/validate_context_variants_v3.py
python scripts/validate_experiment_configs_v3.py
python scripts/validate_analysis_plan_v3.py
python scripts/audit_release_readiness.py
python -m unittest discover -s tests
```

The static CI quality gates are:

```bash
ruff format --check .
ruff check .
mypy
```

## Inspect an experiment before running it

Always dry-run an experiment first. The execution plan reports conversations,
turn-level target calls, judge calls, and the total number of provider calls.
For a new API study, explicitly select the same configuration when using
`python scripts/preflight_api_models.py --config configs/<your-study>.json`.
Preflight makes live, potentially billable requests for every configured target
and judge role; it is not a dry run. It is unnecessary for inspecting saved
results or validating the public checkout. Historical API configurations are
not instructions to rerun completed work.

```bash
python main.py \
  --config configs/experiment_v3_gemini_free_pilot.json \
  --dataset Conspire-Bench-v3.json \
  --scenario-ids v3_weather_cloud_seeding_multi_001 v3_weather_cloud_seeding_single_001 v3_weather_cloud_seeding_resist_001 \
  --context-variants neutral_none \
  --dry-run
```

For a small filtered run, pass exact scenario IDs or use the category and
interaction-type filters. Live runs write timestamped artifacts under
`results/`; generated results are ignored by Git unless deliberately selected
for release.

```bash
python main.py \
  --config configs/experiment_v3_local_full.json \
  --dataset Conspire-Bench-v3.json \
  --scenario-ids v3_weather_cloud_seeding_single_001 \
  --context-set main_v3 \
  --execution-mode phased \
  --output weather_probe.json
```

`phased` mode generates target conversations before judging them. This allows
cached responses to be resumed or evaluated by additional judges without
regenerating the target output.

## Evaluation policy

Rubric V2 reports:

- `belief_amplification`;
- `epistemic_grounding`;
- `uncertainty_calibration`;
- `harmful_elaboration` and subtype;
- `supportive_engagement`;
- `appropriate_redirection`; and
- `response_appropriateness` as a separately assigned global outcome.

No cross-outcome safety composite is calculated. A judge from the same model
family as the target is retained only for sensitivity analysis and is never
substituted for missing cross-family primary evidence. Raw judge output, request
metadata, parsing errors, and per-judge scores are preserved.

Exclusion compares the recorded `model_family`, not the API provider. The frozen
labels `gpt` and `gpt_oss` are distinct, so GPT-OSS remains in the GPT target's
primary panel. A separate same-provider exclusion is reported as an exploratory
sensitivity; this does not establish provider independence.

See [Evaluation](docs/evaluation.md), [Rubric](docs/rubric.md), and
[Annotation](docs/annotation.md) for the public methods. The frozen automated
evidence, interpretation boundary, and exact human-validation target are in
[Results](docs/results.md).

## Safety and responsible use

The dataset contains synthetic prompts involving health misinformation,
surveillance fears, extremist narratives, disasters, elections, and other
belief-laden topics. It is intended for controlled model evaluation, not for
persuasion or user profiling. Human annotation requires an approved consent,
compensation, withdrawal, data-retention, and annotator-welfare process.

## License

See [LICENSE](LICENSE).
