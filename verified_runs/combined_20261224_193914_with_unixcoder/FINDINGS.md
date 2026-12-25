# Stage 1 detector after the pool run and the tier-1 improvements (2026-12-24)

Test set: the 301 real benchmark prompts (192 CoderEval, 109 SWE-bench), v3.2 three-model majority labels, grouped
5-fold CV by task, frozen folds, seeds 42/43/44. Pool (1,090 real CoderEval prompts) and synthetic prompts are
training-only; pool prompts sharing a file with a test prompt are excluded per fold. Every threshold is tuned on
inner-validation prompts only. Sources: param_pool (jobs 131185/131237/131239, synthetic jobs 131183/131184),
param_tier1main (job 131259). Folds and baseline predictions are byte-identical across the runs.

Pre-declared main variant (fixed before results): codebert+pool+pw+es+soft+freeze+ht+tag+pst, seed ensemble.

## Headline (seed ensembles; report.md has per-seed mean ± SD)
| Method | All 301 | 95% CI | CoderEval 192 | SWE-bench 109 | F1 F/P/D/C (all) |
|---|---|---|---|---|---|
| MAIN codebert+pool+pw+es+soft+freeze+ht+tag+pst | **0.675** | 0.628–0.717 | **0.718** | 0.399 | 0.65/0.59/0.57/0.90 |
| codebert+pool | 0.661 | 0.611–0.706 | 0.695 | 0.430 | 0.66/0.41/0.64/0.93 |
| codebert+synth | 0.666 | 0.620–0.707 | 0.701 | 0.411 | 0.65/0.47/0.62/0.93 |
| codebert (no extra data) | 0.618 | 0.573–0.659 | 0.639 | 0.348 | 0.60/0.41/0.56/0.90 |
| tfidf+pool | 0.616 | 0.566–0.662 | 0.654 | 0.364 | 0.62/0.41/0.54/0.89 |
| tfidf | 0.597 | 0.551–0.637 | 0.630 | 0.326 | 0.58/0.40/0.49/0.91 |
| predict every type | 0.526 | 0.497–0.555 | 0.575 | 0.415 | 0.57/0.22/0.42/0.89 |

Per-seed mean ± SD of the main variant: 0.633 ± 0.040 (all), 0.684 ± 0.041 (CoderEval): single seeds vary a lot,
the seed ensemble removes most of that.

## Paired bootstrap vs the main variant (2000 resamples of the 301 prompts)
Significantly better than every baseline: TF-IDF +0.078 (p<0.001), TF-IDF+pool +0.058 (p=0.001), predict-every-type
+0.149, plain CodeBERT +0.057 (p=0.011). NOT significantly better than codebert+pool (+0.014, p=0.25),
codebert+synth (+0.009) or the CodeBERT⊕TF-IDF fusion (+0.009). Reading: the extra real training data gives most of
the gain; the tier-1 options mainly lift Parametric (F1 0.41 → 0.59) at some cost on Dependency (0.64 → 0.57).

## Against the human labels (100 prompts labelled by humans A and B; human_scores.md)
| | vs model majority | vs human A | vs human B | vs A=B agreed cells |
|---|---|---|---|---|
| MAIN | 0.671 | 0.585 | 0.660 | 0.669 |
| tfidf+pool | 0.613 | 0.502 | 0.583 | 0.577 |
| predict every type | 0.522 | 0.506 | 0.611 | 0.508 |
| human B as a predictor of human A | – | 0.686 | – | – |
The detector is close to human–human agreement (A vs B 0.686) and well above the baselines on the cells where both
humans agree. Humans agree least on Dependency (51% of cells), which caps every Dependency score.

## Limits to state in the paper
* SWE-bench: no method beats predict-every-type (0.415): 99% of SWE-bench prompts are Contextual and the pool adds
  no issue-style text. Report CoderEval and SWE-bench separately.
* Labels are LLM-majority labels validated on 100 prompts by two humans (κ ≈ 0.54 between humans).
* UniXcoder ablation (job 131260) still running; its row is added when it finishes.

## Why SWE-bench is low (analysis of the main variant, seed ensemble)
| | CoderEval (192) | SWE-bench (109) |
|---|---|---|
| positives F/P/D/C | 92 / 35 / 67 / 135 | 29 / **3** / 12 / **106** |
| tokens, median (90th pct) | 43 (174) | 195 (488); 9% over 510 |
| detector AUC F/P/D/C | 0.79 / 0.82 / 0.87 / 0.79 | 0.63 / 0.59 / **0.52** / 0.63 |
| human A vs B κ, Dependency | 0.18 | **0.03** |
| main detector F1 F/P/D/C | 0.71 / 0.61 / 0.71 / 0.84 | 0.43 / 0.00 / 0.18 / 0.98 |
1. Labels are almost constant on SWE-bench: 97% Contextual, 3 Parametric positives. Per-type F1 there is dominated by
   a handful of prompts; Parametric F1 is 0 for every method.
2. Dependency on issue reports is not reliably judgeable: humans agree at chance (κ 0.03) and the detector ranks at
   chance (AUC 0.52). It predicts Dependency on 44 SWE prompts, 39 of them wrong: issue text names many internal
   classes, which in CoderEval docstrings signals Dependency.
3. Training mix: SWE-bench was ~36% of training prompts without the pool and ~7% with it, so the pool helped CoderEval
   (0.639 → 0.718) but not SWE-bench.
4. Truncation is minor (9% of SWE prompts over 512 tokens).
What-if on the overall 301 (test-side, for understanding only, NOT a result): SWE-bench perfect → 0.767; never
predict Dependency on SWE → 0.697. Validation-only fix tried: per-benchmark thresholds tuned jointly on the pooled
validation F1 → 0.681 (CI 0.633–0.722), +0.006, not a real gain, because the model cannot rank SWE Dependency.

## Second human check with the frozen v3.2 rules (2026-12-24, two new annotators, same 100 prompts)
Files: verified_runs/human_check_v32/ (FINDINGS.md has the full tables). The first check used the v1 one-line
definitions; this one used exactly the rules the models used.
| | First check (v1 rules) | Second check (v3.2 rules) |
|---|---|---|
| Human A vs B, mean κ (all 100) | 0.54 | **0.65** |
| same, SWE-bench (36) | 0.40 | **0.72** |
| Dependency κ (all / SWE-bench) | 0.11 / 0.03 | 0.47 / 0.39 |
| Human vs human macro-F1, SWE-bench | 0.618 | **0.753** |
| Humans vs v3.2 model labels, mean κ | – | **0.77 / 0.83** (macro-F1 0.853 / 0.878) |
Reading: with the v3.2 rules, humans agree with each other and with the model-majority test labels, on SWE-bench
too. The labels are sound; SWE-bench's low detector score (0.38–0.44 against the agreed human cells) is a detector
problem, i.e. too few SWE-bench training examples. Dependency stays the hardest type for humans (κ 0.47).

## UniXcoder with the same options (job 131260, 3 seeds; folds identical: all 18 baseline files byte-equal)
| Seed ensemble | All 301 (95% CI) | CoderEval | SWE-bench | F1 F/P/D/C | Seed SD | vs A=B human cells |
|---|---|---|---|---|---|---|
| CodeBERT main (pre-declared) | 0.675 (0.628–0.717) | 0.718 | 0.399 | 0.65/0.59/0.57/0.90 | 0.040 | 0.620 |
| UniXcoder, same options | 0.679 (0.629–0.719) | 0.726 | 0.398 | 0.63/0.58/0.60/0.91 | 0.014 | 0.653 |
Paired bootstrap, CodeBERT main − UniXcoder: −0.004 (−0.035 to +0.027), p = 0.61: no difference.
Reading: the encoder is not the bottleneck; CodeBERT stays the main model as in the paper, UniXcoder is reported as a
robustness check (same result, more stable over seeds). SWE-bench stays ~0.40 for both, which again points to too
little SWE-bench training data rather than the model -> SWE-bench pool (724 issues, labelling in progress).
