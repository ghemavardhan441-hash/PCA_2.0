# E1 / E2 results (CoderEval-Python, 128 eligible matched tasks, 3 runs, T = 0.2, n = 1)

## E1. Pass@1 (%) by method and generator (mean ± SD over 3 runs)

| Method | GPT-4.1-mini (G1, original) | GPT-4.1 (G2) | Gemini 4 Neon (G3) | Mean |
|---|---|---|---|---|
| Direct generation | 10.68 ± 1.19 | 13.80 ± 0.45 | not run | — |
| Standard RAG | 17.71 ± 0.90 | 20.83 ± 0.90 | not run | — |
| ClarifyGPT (adapted) | 16.15 ± 1.19 | 16.15 ± 0.45 | not run | — |
| RepoCoder | 22.14 ± 0.90 | 23.96 ± 0.45 | not run | — |
| Full PCA | 15.89 ± 0.90 | 15.89 ± 0.45 | not run | — |

## E2. Does PCA improve on direct generation?

| Model | N | Direct (%) | PCA (%) | Gain (pp) | 95% CI (pp) | McNemar p (task-level, majority of runs) |
|---|---|---|---|---|---|---|
| GPT-4.1-mini (G1, original) | 128 | 10.68 | 15.89 | +5.21 | [+0.78, +10.16] | 0.146 |
| GPT-4.1 (G2) | 128 | 13.80 | 15.89 | +2.08 | [-1.82, +5.99] | 0.727 |

## Added value of PCA over each comparator (paired, tasks resampled)

| Comparator | GPT-4.1-mini (G1, original) | GPT-4.1 (G2) | Gemini 4 Neon (G3) |
|---|---|---|---|
| PCA − Direct generation | +5.21 [+0.78, +10.16] | +2.08 [-1.82, +5.99] | — |
| PCA − Standard RAG | -1.82 [-6.51, +2.60] | -4.95 [-9.64, -0.77] | — |
| PCA − ClarifyGPT (adapted) | -0.26 [-5.21, +5.21] | -0.26 [-5.21, +4.95] | — |
| PCA − RepoCoder | -6.25 [-11.73, -0.78] | -8.07 [-13.54, -2.86] | — |

## Paired outcomes, summed over 3 runs (each row sums to 3 × N)

| Generator | Comparator | Both pass | Both fail | PCA only passes | Comparator only passes | Total |
|---|---|---|---|---|---|---|
| GPT-4.1-mini (G1, original) | Direct generation | 35 | 317 | 26 | 6 | 384 |
| GPT-4.1-mini (G1, original) | Standard RAG | 45 | 300 | 16 | 23 | 384 |
| GPT-4.1-mini (G1, original) | ClarifyGPT (adapted) | 43 | 304 | 18 | 19 | 384 |
| GPT-4.1-mini (G1, original) | RepoCoder | 50 | 288 | 11 | 35 | 384 |
| GPT-4.1 (G2) | Direct generation | 44 | 314 | 17 | 9 | 384 |
| GPT-4.1 (G2) | Standard RAG | 54 | 297 | 7 | 26 | 384 |
| GPT-4.1 (G2) | ClarifyGPT (adapted) | 40 | 301 | 21 | 22 | 384 |
| GPT-4.1 (G2) | RepoCoder | 53 | 284 | 8 | 39 | 384 |

## Notes
* G3 (Gemini 4 Neon) is not reported: the Gemini prepaid credits ran out after 171 of 2,280 generations (HTTP 429
  "prepayment credits are depleted"); its partial files are kept in outputs/e1/harness_neon_credits_depleted/.
  Gemini 3.1 Pro Preview, the first choice, is capped at 250 requests/day on this key.
* ClarifyGPT adaptation: CoderEval functions cannot be executed outside their repository, so the consistency check of the
  three sampled solutions uses an LLM judge (gpt-4.1-mini) instead of execution on generated inputs. It judged 126 of 152
  tasks inconsistent and asked 378 questions, answered by the same simulated developer as PCA.
* Checks on the retrieval baselines: their gain is the same on tasks whose retrieved snippets include a test file (38) and
  on the rest (90); near-verbatim copies of the reference are 3-4 of 25-32 passes (Direct and PCA: 0).
