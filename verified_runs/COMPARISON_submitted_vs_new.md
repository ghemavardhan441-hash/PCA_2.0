# Submitted paper vs leak-free rerun: side-by-side

Status: ✅ matches or beats the submitted number · ⚠️ lower but close · ❌ clearly lower.
"New" = the leak-free rerun. Stage 6 uses the 3-run mean unless marked "run 1".

## Stage 1: ambiguity detector (Table 5)

| Metric | Submitted | New | Status | Why it differs |
|---|---|---|---|---|
| Macro-F1 | 0.766 | 0.716 (CoderEval only: 0.739) | ❌ | Submitted split put copies of one task in both train and test; new score is on unseen tasks |
| F1 Functional | 0.85 | 0.69 | ❌ | Same leak; Functional also has the loosest definition |
| F1 Parametric | 0.77 | 0.57 | ❌ | Only 38 positive prompts out of 301 |
| F1 Dependency | 0.68 | 0.70 | ✅ | |
| F1 Contextual | 0.76 | 0.91 | ✅ | |
| ROC-AUC F / P / D / C | 0.801 / 0.843 / 0.829 / 0.820 | 0.782 / 0.822 / 0.897 / 0.897 | ⚠️ / ⚠️ / ✅ / ✅ | |
| AP F / P / D / C | 0.848 / 0.755 / 0.724 / 0.785 | 0.716 / 0.603 / 0.780 / 0.972 | ❌ / ❌ / ✅ / ✅ | |

## Stage 2: repository resolution (Table 6)

| Metric | Submitted | New | Status | Why it differs |
|---|---|---|---|---|
| Ambiguities with repository support | 66.3% (1,097 of 1,655) | 52.4% (of 963) | ❌ | Submitted run retrieved the target function itself for 45% of instances; it is now masked |
| Functional | 63.8% | 41.4% | ❌ | Functional needs the target's own behaviour, which is now hidden |
| Parametric | 65.0% | 69.9% | ✅ | |
| Dependency | 67.3% | 74.8% | ✅ | |
| Contextual | 71.4% | 45.9% | ❌ | Same masking effect |

## Stages 3–4: cascade and questions

| Metric | Submitted | New | Status | Why it differs |
|---|---|---|---|---|
| Queue reduction from cascade pruning | 30.4% | 6.3% | ❌ | The submitted code never applied the cascade, so 30.4% was not produced by the code |
| Prompts that reach the question stage | 37.5% | 47.4% (220 of 464) | ❌ (more questions) | Fewer ambiguities are resolved from the repository |
| BERTScore P / R / F1 | 0.883 / 0.874 / 0.878 | 0.883 / 0.874 / 0.878 | ✅ | |

## Stage 6: end-to-end Pass@1 on CoderEval (Tables 8–9)

| Metric | Submitted | New | Status | Why it differs |
|---|---|---|---|---|
| Pooled baseline | 9.29% | 11.45% (run 1: 11.02%) | — | Higher baseline: different model versions served by the APIs |
| Pooled PCA | 17.28% | 16.34% (run 1: 17.49%) | ⚠️ (run 1 ✅) | PCA reaches about the same level |
| **Pooled gain** | **+7.99 pp** | **+4.90 ± 1.39 pp** (run 1: +6.48) | ❌ | Higher baseline plus more pass→fail regressions |
| Fail→pass / pass→fail | 38 / 1 | 37 / 7 (runs 2–3: 28 / 8, 28 / 10) | ❌ | PCA now breaks 7–10 tasks that the baseline solved |
| McNemar p | < 0.001 | 5.3e-6, 1.2e-3, 5.1e-3 | ✅ | Significant in all three runs |
| DeepSeek baseline → PCA | 5.96 → 13.91 (+7.95) | 11.04 → 14.79 (+3.75) | ❌ | DeepSeek-V4.1 is a different, stronger model, so the baseline is higher |
| GPT-4.1-mini baseline → PCA | 11.25 → 21.25 (+10.00) | 9.65 → 14.04 (+4.39) | ❌ | Biggest gap: PCA Pass@1 is 7 pp lower |
| Gemini baseline → PCA | 10.53 → 16.45 (+5.92) | 13.54 → 20.00 (+6.46) | ✅ | Served model is Gemini-3.5-Flash-Lite |
| External-factor failure rate (pooled) | 93.3 → 85.8 (−7.5 pp) | 91.9 → 86.7 (−5.2 pp) | ❌ | Follows from the smaller gain |
| Relative failure reduction F / P / D / C | 8.4 / 8.4 / 7.9 / 8.2% | 4.9 / 6.4 / 4.2 / 5.4% | ❌ | Same |

## Ablation (Table 11)

| Configuration | Submitted | New (run 1) | Status |
|---|---|---|---|
| Original prompt | 10.37 | 11.02 | — |
| Generic self-clarification | 10.58 (+0.21) | 11.45 (+0.43) | ✅ |
| Repository retrieval only | 13.39 (+3.02) | 14.25 (+3.24) | ✅ |
| Clarification only | 12.31 (+1.94) | 13.17 (+2.16) | ✅ |
| Full PCA | 17.28 (+6.91) | 17.49 (+6.48) | ⚠️ |
| PCA without detector | not reported | 15.12 (+4.10) | new |
| Oracle answers | not reported | 20.09 (+9.07) | new |

## Controlled HumanEval study (Table 12)

| Type | Submitted | New | Status |
|---|---|---|---|
| Functional / Parametric / Contextual | identical | identical | ✅ (same run) |
| Pooled clean / ambiguous / clarified | 65.0 / 50.6 / 66.1 (107.7%) | 64.2 / 53.3 / 64.6 (103.8%) | ⚠️ | The submitted pooled value left out Dependency |

## Where the gap really is

1. **Pass@1 gain (+4.9 vs +7.99 pp).** This is the headline gap. PCA itself reaches the same level (17.49% in run 1 vs 17.28%). The gain is smaller because the baseline is higher, and because PCA now turns 7–10 passing tasks into failures (submitted: 1). GPT-4.1-mini accounts for most of the gap.
2. **Repository resolution (52.4 vs 66.3%).** This is the direct cost of masking the target function. Functional and Contextual dropped; Parametric and Dependency went up.
3. **Detector macro-F1 (0.716 vs 0.766).** This is the cost of testing on unseen tasks. Functional and Parametric dropped; Dependency and Contextual went up.
4. **Cascade (6.3 vs 30.4%).** The submitted number did not come from the code.

Already at or above the submitted level: BERTScore, every ablation gain except full PCA (within 0.4 pp), Gemini's gain, McNemar significance, and the HumanEval per-type results.
