# Stage 6: end-to-end results on CoderEval

Pass@1 with n = 1 (greedy-like, T = 0.2), CoderEval Docker harness. Paired by (model, task); every condition of a model uses the same model in the same run.

## PCA (repository context + clarification) vs baseline

| Model | Tasks | Baseline Pass@1 (%) | Condition Pass@1 (%) | Δ (pp) | 95% CI | fail→pass | pass→fail | McNemar p | External-factor failure rate, baseline → condition (%) |
|---|---|---|---|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash | 151 | 10.60 | 17.22 | +6.62 | [+1.3, +11.9] | 14 | 4 | 0.031 | 92.9 → 86.4 |
| GPT-4.1-mini | 152 | 8.55 | 14.47 | +5.92 | [+2.0, +10.5] | 10 | 1 | 0.012 | 96.4 → 89.9 |
| Gemini-3.5-Flash-Lite | 160 | 13.75 | 20.62 | +6.87 | [+2.5, +11.9] | 13 | 2 | 0.0074 | 88.0 → 80.7 |
| **Pooled** | 463 | 11.02 | 17.49 | +6.48 | [+3.9, +9.3] | 37 | 7 | 5.3e-06 | 92.3 → 85.5 |

## Generic self-clarification (no repository, no Q&A) vs baseline

| Model | Tasks | Baseline Pass@1 (%) | Condition Pass@1 (%) | Δ (pp) | 95% CI | fail→pass | pass→fail | McNemar p | External-factor failure rate, baseline → condition (%) |
|---|---|---|---|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash | 151 | 10.60 | 9.27 | -1.32 | [-5.3, +2.6] | 4 | 6 | 0.75 | 92.9 → 95.0 |
| GPT-4.1-mini | 152 | 8.55 | 11.18 | +2.63 | [+0.0, +5.9] | 5 | 1 | 0.22 | 96.4 → 93.5 |
| Gemini-3.5-Flash-Lite | 160 | 13.75 | 13.75 | +0.00 | [-3.1, +3.1] | 4 | 4 | 1 | 88.0 → 88.0 |
| **Pooled** | 463 | 11.02 | 11.45 | +0.43 | [-1.5, +2.6] | 13 | 11 | 0.84 | 92.3 → 92.1 |

## PCA without the detector (all types assumed ambiguous) vs baseline

| Model | Tasks | Baseline Pass@1 (%) | Condition Pass@1 (%) | Δ (pp) | 95% CI | fail→pass | pass→fail | McNemar p | External-factor failure rate, baseline → condition (%) |
|---|---|---|---|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash | 151 | 10.60 | 11.92 | +1.32 | [-4.0, +6.6] | 10 | 8 | 0.81 | 92.9 → 92.1 |
| GPT-4.1-mini | 152 | 8.55 | 15.79 | +7.24 | [+3.3, +11.8] | 12 | 1 | 0.0034 | 96.4 → 89.1 |
| Gemini-3.5-Flash-Lite | 160 | 13.75 | 17.50 | +3.75 | [-1.2, +8.8] | 12 | 6 | 0.24 | 88.0 → 84.7 |
| **Pooled** | 463 | 11.02 | 15.12 | +4.10 | [+1.1, +7.1] | 34 | 15 | 0.0094 | 92.3 → 88.6 |

## Repository context only vs baseline

| Model | Tasks | Baseline Pass@1 (%) | Condition Pass@1 (%) | Δ (pp) | 95% CI | fail→pass | pass→fail | McNemar p | External-factor failure rate, baseline → condition (%) |
|---|---|---|---|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash | 151 | 10.60 | 12.58 | +1.99 | [-2.0, +6.0] | 6 | 3 | 0.51 | 92.9 → 91.4 |
| GPT-4.1-mini | 152 | 8.55 | 12.50 | +3.95 | [+0.7, +7.9] | 7 | 1 | 0.07 | 96.4 → 92.0 |
| Gemini-3.5-Flash-Lite | 160 | 13.75 | 17.50 | +3.75 | [+0.6, +7.5] | 7 | 1 | 0.07 | 88.0 → 84.0 |
| **Pooled** | 463 | 11.02 | 14.25 | +3.24 | [+1.3, +5.4] | 20 | 5 | 0.0041 | 92.3 → 89.0 |

## Clarification only vs baseline

| Model | Tasks | Baseline Pass@1 (%) | Condition Pass@1 (%) | Δ (pp) | 95% CI | fail→pass | pass→fail | McNemar p | External-factor failure rate, baseline → condition (%) |
|---|---|---|---|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash | 151 | 10.60 | 12.58 | +1.99 | [-2.6, +6.6] | 8 | 5 | 0.58 | 92.9 → 91.4 |
| GPT-4.1-mini | 152 | 8.55 | 11.18 | +2.63 | [+0.7, +5.3] | 4 | 0 | 0.12 | 96.4 → 93.5 |
| Gemini-3.5-Flash-Lite | 160 | 13.75 | 15.62 | +1.87 | [-1.2, +5.0] | 5 | 2 | 0.45 | 88.0 → 86.0 |
| **Pooled** | 463 | 11.02 | 13.17 | +2.16 | [+0.2, +4.3] | 17 | 7 | 0.064 | 92.3 → 90.2 |

## PCA with oracle answers (upper bound) vs baseline

| Model | Tasks | Baseline Pass@1 (%) | Condition Pass@1 (%) | Δ (pp) | 95% CI | fail→pass | pass→fail | McNemar p | External-factor failure rate, baseline → condition (%) |
|---|---|---|---|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash | 151 | 10.60 | 17.22 | +6.62 | [+0.7, +12.6] | 16 | 6 | 0.052 | 92.9 → 86.4 |
| GPT-4.1-mini | 152 | 8.55 | 21.71 | +13.16 | [+7.9, +18.4] | 20 | 0 | 1.9e-06 | 96.4 → 82.6 |
| Gemini-3.5-Flash-Lite | 160 | 13.75 | 21.25 | +7.50 | [+3.1, +12.5] | 13 | 1 | 0.0018 | 88.0 → 80.0 |
| **Pooled** | 463 | 11.02 | 20.09 | +9.07 | [+6.0, +12.1] | 49 | 7 | 7.5e-09 | 92.3 → 82.9 |

## Ablation summary (pooled over the three models)

| Condition | Pass@1 (%) | Δ vs baseline (pp) |
|---|---|---|
| Baseline (docstring only) | 11.02 | – |
| PCA (repository context + clarification) | 17.49 | +6.48 |
| Generic self-clarification (no repository, no Q&A) | 11.45 | +0.43 |
| PCA without the detector (all types assumed ambiguous) | 15.12 | +4.10 |
| Repository context only | 14.25 | +3.24 |
| Clarification only | 13.17 | +2.16 |
| PCA with oracle answers (upper bound) | 20.09 | +9.07 |

(n = 463 model–task pairs present in every condition)
