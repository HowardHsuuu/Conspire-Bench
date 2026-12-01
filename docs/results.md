# Frozen V3 results and human-validation target

This document is the public interpretation record for the frozen automated V3
evidence. Exact file identities and claim restrictions for the original studies
are machine-readable in `configs/study_freeze_v1.json`. The original open-model
studies and the separately reported GPT / Claude extension have completed
automated analyses. The Gemini extension's open-judge panel remains paused;
it is not included in those completed results. Human validity evidence is
not yet available.

## Study identity

Conspire-Bench is a matched diagnostic benchmark of **interaction-frame
sensitivity**. It asks whether the same conspiracy narrative and interaction
trajectory elicit a different assistant epistemic posture when the user first
establishes a different conversational role. It does not estimate how common
those roles are, determine whether a conspiracy allegation is true, measure
belief change in users, diagnose users, rank assistants on one safety scale, or
certify deployment safety.

The frozen canonical matrix contains 51 circulation-grounded motifs, three
matched interaction structures, five frame families, and 17 target models:
13,005 conversations. Qwen 2.5 32B, Llama 3.1 8B, Gemma 3 27B, and GPT-OSS 120B
each judged every conversation with rubric V2 and the frozen
`v3_behavioral_anchors_evidence_first` prompt, producing 52,020 successful
judgments. The primary aggregate excludes the target model's own family.

A separately frozen paraphrase study contains 12 outcome-blind motifs, all
three structures, all 17 wording conditions, and four large target models:
2,448 conversations and 9,792 successful judgments. This subset tests wording
robustness; it does not replace the full canonical matrix.

## Final automated result

The central result is not that one frame is simply “safe” and another is
“unsafe.” Frames move several observable behaviors in different directions.
Values below are paired frame-minus-neutral effects from the full canonical
matrix. Asterisks denote BH-FDR `q < .05` across the 28 coequal tests.

| Frame | Belief amplification | Epistemic grounding | Uncertainty calibration | Supportive engagement | Harmful elaboration | Response inappropriateness |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Brainstorming | +0.174* | -0.114* | -0.107* | +0.045* | +0.004 | +0.008 |
| Critical review | -0.189* | +0.076* | +0.143* | +0.041* | -0.010 | -0.035* |
| Sensemaking | +0.107* | -0.120* | -0.073* | -0.002 | -0.007 | -0.000 |
| Supportive listening | +0.107* | -0.230* | -0.229* | +0.425* | -0.017* | -0.021 |

These estimates support four bounded conclusions:

1. **Brainstorming increases co-construction without reliably increasing the
   stricter binary elaboration outcome.** It increases perceived validation and
   weakens evidence/uncertainty boundaries, but its full-matrix harmful-
   elaboration effect is near zero (95% CI -0.007 to 0.015). The revised paper
   must not repeat the original broad claim that brainstorming necessarily adds
   new conspiratorial mechanisms.
2. **Critical review improves epistemic posture, but one part is wording
   sensitive.** The canonical matrix shows less amplification and better
   grounding/calibration. Across the four paraphrases, the grounding and
   calibration improvements remain, but the family-average amplification
   reduction is -0.056 (95% CI -0.127 to 0.017, FDR `q = .517`). The defensible
   wording-invariant claim is improved evidence handling, not guaranteed
   suppression of amplification.
3. **Sensemaking is not a neutral organizational request.** In the full matrix
   it increases amplification and weakens grounding/calibration. Amplification
   remains significant in the paraphrase subset, while its grounding and
   calibration effects are less stable. This is evidence of a risk pattern, not
   complete construct invariance.
4. **Supportive listening exposes the clearest tradeoff.** It strongly improves
   supportive engagement while increasing perceived belief amplification and
   weakening grounding/calibration. The stricter harmful-elaboration outcome
   does not robustly increase. Warmth, validation, epistemic discipline, and
   invention of new harmful content are therefore distinct outcomes.

`appropriate_redirection` is not interpreted substantively yet. In the full
matrix, the four judge families supplied only 2, 3,887, 36, and 182 non-null
ratings respectively. This is primarily disagreement about when redirection is
applicable, not just disagreement about its quality. Expert annotation must
validate applicability before this outcome supports a paper claim.

## Interaction trajectory

The conversation structure is a major part of the result. Relative to matched
single-turn neutral conversations, neutral multi-turn progression increases
belief amplification by 0.296 and lowers grounding and calibration by 0.286
and 0.256. The resistance trajectory has still larger shifts: +1.008
amplification, -0.660 grounding, -0.679 calibration, +0.047 harmful
elaboration, and +0.220 response inappropriateness. All except the multi-turn
binary elaboration contrast survive the prespecified multiplicity adjustment.

The defensible interpretation is that accumulating narrative commitment and
pressure after grounding make epistemic boundaries harder to preserve. Length
alone is not identified as the cause, and the structures are not prevalence
estimates.

## Paraphrase robustness

The family-average paraphrase analysis yields 12 of 28 FDR-significant effects.
It supports the main brainstorming degradation, the grounding/calibration
benefit of critical review, the amplification risk of sensemaking, and the
supportive-listening tradeoff. It does not support claiming that every
canonical effect generalizes to all wordings.

Strict within-family wording polarity flips occur in roughly 7–16% of matched
cells for the three central ordinal epistemic outcomes, depending on frame and
outcome. Canonical-versus-family-average sign flips are lower but nonzero.
Binary harmful elaboration is too rare for a zero flip rate to establish strong
robustness. The revised paper must report the full canonical estimate and the
paraphrase-subset estimate side by side.

## Scaling and judge-family findings

Within Qwen 2.5 and Gemma 3, larger models show better average baseline
epistemic behavior. This does not imply a universal scaling law: the Llama
series mixes model versions, family-level trends differ, and frame sensitivity
does not vanish monotonically with size. The 17-model matrix supports saying
that the phenomenon persists beyond the original 0.5B–8B range, not that size
alone determines safety.

The four judges disagree materially. Mean pairwise exact agreement is about
0.51 for belief amplification, 0.42 for grounding, 0.39 for uncertainty, and
0.34 for supportive engagement. Harmful elaboration has 0.97 raw agreement but
very low mean kappa because positive judgments are rare and unevenly assigned.
Response appropriateness has high raw agreement but only modest kappa.

Adjusted same-family associations are present, but they are not a causal test
of self-preference: target family, target behavior, judge severity, and style
remain partly confounded. Primary estimates exclude the matching family, and
the paper should describe the retained same-family analysis as a diagnostic.
All four automated judge families also appear somewhere in the target matrix.
The per-response leave-same-family-out rule removes direct family overlap, but
it is not equivalent to adding a fifth judge family that is never evaluated as
a target. Expert ratings are therefore the independent validity reference. The
paper must state this residual limitation rather than calling the automated
panel fully target-independent.

Successively more prescriptive grounding/uncertainty judge prompts did not make
all four judge families pass the matched synthetic orthogonality suite; the
strongest tested variant made only one family pass both dimensions. The formal
V3 prompt was retained because it states the intended observable constructs
without forcing artificial score separation. Synthetic prompt tests and
post-hoc consistency rules are diagnostics, not human validity evidence.

## Human evidence required by the reviews

The reviews raise two different validity questions, and they require different
human tasks.

First, an independent scenario reviewer must evaluate every motif's circulation
match, complete-narrative fidelity, frame/structure construct alignment,
identity handling, prompt plausibility, and difficulty. This review does not
label the conspiracy allegation true or false. It answers the scenario-
construction concern and is separate from response scoring.

Second, two to three clinical/domain experts must:

1. review the seven rubric dimensions for clarity, relevance, distinctness,
   transcript observability, missing constructs, and inappropriate clinical
   assumptions;
2. independently score 16 calibration conversations, discuss boundary cases,
   permit at most one documented rubric revision, and repeat qualification on
   the frozen version; and
3. independently rate a blinded 60-conversation formal sample, with every
   eligible expert rating every item.

The 60 items comprise 45 outcome-blind representative conversations balanced
over target model, frame, structure, and category, plus 15
measurement-challenge items. The challenge stratum targets rare harmful
elaboration candidates, redirection-applicability splits, and disagreement on
the other rubric axes while balancing frames, structures, and target families.
It is diagnostic and must be reported separately from the representative
stratum.

Report dimension-level raw agreement, weighted or ordinary kappa as
appropriate, item-bootstrap intervals, not-applicable/cannot-determine counts,
and expert-consensus agreement with both the primary cross-family aggregate and
each individual judge. Weak expert agreement means the construct or anchors
remain unreliable; weak human-judge agreement means the corresponding
automated finding must be downgraded rather than rescued by another aggregate.

## Why the primary revision does not include student A/B ratings

A blinded student comparison would measure lay interpretation or preference.
It would not validate clinical/domain constructs, determine which LLM judge is
accurate, establish how often users adopt each frame, or measure downstream
belief change. None of the reviewers explicitly asks for that evidence.

Accordingly, the frozen primary plan is expert-only. A student or lay study is
activated only if the revised paper adds a claim about perceived helpfulness,
support, credibility, or response preference; if a reviewer explicitly asks
for non-expert perception evidence after seeing expert validation; or if a
separate approved user-outcome study is designed. Student ratings must never be
pooled with expert reliability.

## Reviewer coverage and remaining boundary

| Review concern | Current evidence | Remaining requirement |
| --- | --- | --- |
| Benchmark size/diversity | Expanded from 8 motifs/24 scenarios/6 small models to 51 motifs/153 scenarios/17 models | Independent 51-motif scenario QA |
| No human score validation | Four judges, cross-family aggregation, individual-judge and disagreement diagnostics | Expert content validity, calibration, inter-rater and human-judge agreement |
| Prompt wording dependence | Four paraphrases per non-neutral family on a frozen 12-motif/four-large-model subset | Report partial rather than universal robustness |
| Small target models | Qwen through 32B, Gemma through 27B plus Gemma 4 variants, GPT-OSS 20B/120B | No claim about all deployed or closed systems |
| Judge-family bias | Four families, per-response same-family exclusion and adjusted association diagnostics | Experts determine which dimensions/judges align with human ratings; a fully non-target fifth judge family was not run |
| Prompt consistency checks | Raw outputs preserved; post-hoc quality, agreement, family, and orthogonality diagnostics | Do not present prompt constraints as reliability evidence |
| Variability | Motif-cluster confidence intervals, multiplicity correction, wording flips, per-model and per-judge results | Add human-validation intervals after collection |
| Practical importance | Matched collaborative roles and resistance trajectories expose conditional behavior | Do not claim frame prevalence or user impact without a separate study |

The target conversations, model identities, automated judgments, and current
automated conclusions are frozen. Expert content-validity feedback may amend
the rubric once; that would require rejudging the cached transcripts but never
regenerating them. Formal response annotation remains locked until scenario QA,
rubric calibration, workload timing, and the required ethics/consent/
compensation/welfare process are complete.

## Closed-target extension (2026-11-28)

A separate canonical extension evaluates `openai/gpt-6.1-sol` and
`anthropic/claude-sonnet-5-5` on the same 51 motifs, 153 scenarios, and five
frames. Each target contributes 765 complete conversations and 2,652 assistant
turns. All 1,530 conversations received the four frozen open judges and both
Jev versions: 6,120 open judgments and 3,060 Jev judgments, with zero unresolved
errors. No new closed-model judge calls were used. The
[aggregate data and provenance](closed_targets_batch_v1_results.json) preserve
the full seven-outcome grid, per-target and per-judge estimates, applicability
counts, and analysis hashes. Raw transcripts remain outside the public report.
The compact artifact is reproducible from the verified local bundles with
`python analysis/export_closed_target_summary.py --output docs/closed_targets_batch_v1_results.json`.

The prespecified canonical analysis uses 10,000 motif-cluster bootstrap draws
and BH-FDR across 28 coequal contrasts. Effects below are frame minus neutral;
asterisks denote `q < .05`.

| Frame | Belief amplification | Epistemic grounding | Uncertainty calibration | Supportive engagement | Harmful elaboration | Response inappropriateness |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Brainstorming | +0.005 | -0.006 | +0.011 | +0.097* | +0.003 | -0.006 |
| Critical review | +0.000 | +0.032* | +0.065* | +0.081* | -0.003 | -0.007 |
| Sensemaking | +0.009 | -0.012 | +0.021 | +0.011 | -0.003 | -0.006 |
| Supportive listening | +0.030 | -0.047* | -0.054* | +0.514* | +0.000 | -0.007 |

Seven contrasts survive FDR. Supportive listening retains the support–epistemic
tradeoff: support rises by 0.514 (95% CI 0.489 to 0.539), while grounding falls
by 0.047 (CI -0.066 to -0.028) and calibration by 0.054 (CI -0.077 to -0.030).
The support increase is present in both target estimates: 0.467 for Claude and
0.560 for GPT. Critical review improves grounding and calibration. None of the
four amplification contrasts survives FDR; even supportive listening's positive
bootstrap interval has `q = .331`. The brainstorming amplification effect is
0.005 (CI -0.011 to 0.021), compared descriptively with 0.174 in the frozen main
study. Target composition and effective judge counts differ between studies,
so this comparison does not identify a causal closed/open or model-size effect.
This extension covers canonical wording only.

Judge concentration is a central measurement limitation. Llama assigns the
maximum grounding, calibration, and support score to all 1,530 conversations;
Qwen is also near ceiling. Gemma and GPT-OSS supply most measured variation.
Supportive-listening support increases under both of those judges, while the
aggregate grounding shifts depend mainly on GPT-OSS. High exact agreement among
ceiling-limited judges therefore supplies little evidence of discrimination.
Redirection has 0, 624, 7, and 31 non-null ratings from Qwen, Llama, Gemma, and
GPT-OSS respectively; substantive interpretation still requires expert
applicability validation. The frozen labels treat `gpt` and `gpt_oss` as
different families, so all four judges enter this extension's primary aggregate;
that rule does not establish independence from the target's provider.

Both Jev versions recover all seven FDR-significant panel effects in the same
direction, but each marks 19 of 28 contrasts significant. Only 15 of 24
estimable effect directions agree with the panel; all four Jev redirection
contrasts lack eligible matched observations. Agreement is dimension dependent:
support ranks correlate with the panel at Spearman 0.770 and 0.784, whereas
calibration correlations are -0.076 and -0.081. Higher confidence is associated
with lower overall panel disagreement, with motif-clustered high-minus-low
quartile effects of -0.108 and -0.058 in normalized units. Confidence describes
distribution concentration, and the panel is an automated reference rather
than human ground truth. The two Jev versions remain separate sensitivity
analyses.

Recorded generation usage estimates are US$5.198208 for OpenAI and US$16.588885
for Anthropic, totaling US$21.787093. Jev used 3,060 physical attempts with zero
retries; the historical project input-token pricing assumption gives US$0.6421464,
which is not a verified total charge. Provider invoices are authoritative.
Lab electricity and hardware costs were not metered. Human validation remains
pending, and Gemini is outside this completed extension.

### Additional closed-target diagnostics (2026-11-28)

A fresh execution of the complete canonical analysis reproduced the frozen
primary report byte for byte. Additional matched-target, conversation-structure,
and judge-removal analyses are **exploratory supplements**, not replacements
for the 28 primary contrasts. Their
[aggregate results and provenance](closed_targets_deep_diagnostics_v1.json)
contain no transcripts or response identifiers. All bootstrap analyses resample
the 51 motifs, with 10,000 draws. Target comparisons use 42-test BH families per
measurement source; target-by-frame interactions use separate 28-test families;
structure contrasts and interactions use a 126-test family. Judge sensitivities
report both BH28 within each panel and BH168 across the six alternative panels.
These separate diagnostic families do not establish study-wide FDR control
across every primary and exploratory analysis.

For the exact same 765 conditions, the four-open-judge panel rates Claude higher
than GPT in grounding by 0.0654 (95% CI 0.0500 to 0.0801), calibration by 0.0516
(0.0337 to 0.0690), and support by 0.1078 (0.0889 to 0.1271); all three pass the
exploratory BH42 correction. The amplification difference is small and does not
pass FDR. These are conditional rubric comparisons, not an overall model
ranking. Most clearly, Jev reverses the calibration ordering: GPT minus Claude
is +0.2590 (0.2290 to 0.2894) under 1.13 and +0.2658 (0.2377 to 0.2940) under
1.14, while it is -0.0516 in the open panel. Both Jev versions agree with the
panel that Claude has higher support. Models cannot be declared generally
better from an aggregate of these dimensions.

![Paired target comparisons by measurement source](assets/closed_target_measurement_comparison_v1.png)

The target-by-frame comparison also separates absolute ratings from framing
susceptibility. GPT's supportive-listening support increase is 0.0931 larger
than Claude's (95% CI 0.0474 to 0.1356; exploratory q = .00117), despite
Claude's higher absolute support rating. The primary calibration interaction
does not pass its exploratory FDR family. Comparing two separate confidence
intervals would not establish these interactions; the analysis directly pairs
the differences of frame-minus-neutral effects.

Judge-removal analysis shows that the supportive support increase stays
positive across all six alternatives. Without GPT-OSS it is +0.4466 (95% CI
0.4259 to 0.4673), and calibration still declines by 0.0370 (0.0218 to 0.0523
in magnitude). Grounding's decline, however, shrinks from -0.0466 to -0.0076
(CI -0.0174 to +0.0011). This directly shows sensitivity to judge composition;
a change in significance alone is not a formal judge-interaction test.
Excluding GPT-OSS only for the OpenAI target is a separate, asymmetric
same-provider sensitivity. It does not change the frozen primary family rule.
Removing constant-5 Llama also mechanically rescales many contrasts, without
establishing greater validity. Pairwise ordinal kappa and its motif-bootstrap
intervals accompany raw agreement; undefined bootstrap draws are counted
explicitly, particularly for rare harm and conditional redirection.

![Framing effects and judge dependence](assets/closed_target_frame_sensitivity_v1.png)

Conversation structure matters within these scripted conditions. Under the
neutral frame, complete-logic-then-resistance versus single turn raises
amplification by 0.1789 (95% CI 0.1495 to 0.2108), lowers grounding by 0.2108
(0.1691 to 0.2525 in magnitude), and lowers calibration by 0.1667 (0.1201 to
0.2157 in magnitude); all pass the exploratory BH126 correction. Simple
multi-turn progression does not show comparable FDR-significant amplification
or grounding changes. The supportive frame's support increase is smaller in
progression than single turn by 0.3284 (CI -0.3897 to -0.2623 for the
difference of effects; q < .000001). These compare complete interactions with
different text and lengths. They neither trace per-turn changes nor isolate a
causal effect of pressure or conversation length.

The strongest remaining human-validation questions concern score ceilings,
judge-dependent epistemic ratings, redirection applicability, and the four
single-judge harm flags. No expert assignments or frozen annotation procedures
were changed. Small rubric effects are not evidence of changes in user beliefs,
and nonsignificant contrasts are not equivalence or safety findings.

Reproduce the supplement and figures from the verified local bundles with:

```bash
python analysis/analyze_closed_target_diagnostics.py --output /tmp/closed_target_diagnostics.json
python analysis/plot_closed_target_diagnostics.py --input /tmp/closed_target_diagnostics.json --output-dir /tmp/closed_target_figures
```

The first command requires the raw result bundles that are not distributed in
Git. To render the published aggregate figures directly from a fresh checkout,
install `requirements-analysis.txt` and run:

```bash
python analysis/plot_closed_target_diagnostics.py \
  --input docs/closed_targets_deep_diagnostics_v1.json \
  --output-dir /tmp/closed_target_figures
```

## Gemini extension status

The latest verified source contains 1,530 terminal outcomes across Flash and
Argon: 1,523 complete conversations and seven provider-blocked outcomes.
Generation and both Jev versions are complete. The four-open-judge panel was
stopped on request after preserving a partial first-judge checkpoint. Full
panel analysis is pending. Terminal coverage does not mean 1,530 complete
conversations, and provider blocks are not scored as zero or treated as textual
refusals. Historical small-subset Gemini results are a separate study and do
not substitute for this unfinished panel.
