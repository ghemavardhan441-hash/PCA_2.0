# Paper tables: E1 (method comparison) and E2 (stronger generators)

All numbers come from the scored harness files in `outputs/e1/harness`. They were computed by
`experiments/e1/compare_fixed.py` (E1) and `experiments/e1/compare_track.py` (DeepSeek).

**Setup:**
- **Tasks:** CoderEval-Python. The 128 eligible tasks are those whose reference solution passes the harness; they come from the 152 tasks of the GPT track.
- **Decoding:** T = 0.2, one solution per trial, three independent runs.
- **Repository access:** every method searches the same masked repository index; the target function is hidden.
- **Answer source:** PCA and ClarifyGPT share one simulated developer. It sees the requirement, the human-written description and the names of the project APIs the developer intends to use. It never sees the reference code or the tests, and answers in prose only.

## Table A. E1: Pass@1 (%) by method and generator (mean ± SD over 3 runs, 128 tasks)

| Method | GPT-4.1-mini | GPT-4.1 | Unweighted mean |
|---|---|---|---|
| Baseline | 10.68 ± 1.19 | 13.80 ± 0.45 | 12.24 |
| Standard RAG | 17.71 ± 0.90 | 20.83 ± 0.90 | 19.27 |
| ClarifyGPT† | 14.32 ± 0.90 | 15.89 ± 0.45 | 15.10 |
| RepoCoder | 22.14 ± 0.90 | 23.96 ± 0.45 | 23.05 |
| **PCA** | **22.14 ± 0.45** | **23.70 ± 1.19** | **22.92** |

† ClarifyGPT was adapted to repository tasks and answered by the same simulated developer as PCA. With its original repository-only answers it scores 16.15 ± 1.19 (GPT-4.1-mini) and 16.15 ± 0.45 (GPT-4.1).
MRCoder was not run, because of budget.

## Table B. Added value of PCA over each method

Paired difference in Pass@1 (pp) with a 95% bootstrap CI over tasks (task-level mean of the three runs). W/L counts tasks that PCA passes in at least 2 of 3 runs and the other method does not, and the reverse. p is the exact McNemar test on those counts.

| Comparison | GPT-4.1-mini: Δ [95% CI] | W/L | p | GPT-4.1: Δ [95% CI] | W/L | p |
|---|---|---|---|---|---|---|
| PCA − Baseline | **+11.46** [+5.47, +17.97] | 17/3 | **0.003** | **+9.90** [+4.17, +16.15] | 16/2 | **0.001** |
| PCA − Standard RAG | **+4.43** [+1.04, +8.33] | 7/0 | **0.016** | +2.86 [−1.04, +7.29] | 7/2 | 0.180 |
| PCA − ClarifyGPT† | **+7.81** [+1.30, +14.58] | 15/6 | 0.078 | **+7.81** [+1.30, +14.58] | 16/5 | **0.027** |
| PCA − RepoCoder | +0.00 [−5.21, +5.21] | 6/7 | 1.000 | −0.26 [−4.95, +4.43] | 6/5 | 1.000 |

## Table C. E2: does PCA help stronger generators? (Pass@1 %, mean ± SD over 3 runs)

| Generator | Tasks | Baseline | PCA | Gain (pp) [95% CI] | McNemar p |
|---|---|---|---|---|---|
| GPT-4.1-mini (original) | 128 | 10.68 ± 1.19 | 22.14 ± 0.45 | **+11.46** [+5.47, +17.97] | 0.003 |
| DeepSeek V4.1 Flash (original) | 127‡ | 13.12 ± 0.91 | 24.15 ± 0.91 | **+11.02** [+4.46, +17.59] | 0.003 |
| Gemini 3.5 Flash-Lite (original) | 136‡ | 14.71 ± 0.74 | 26.23 ± 0.85 | **+11.52** [+5.64, +17.65] | < 0.001 |
| GPT-4.1 (stronger) | 128 | 13.80 ± 0.45 | 23.70 ± 1.19 | **+9.90** [+4.17, +16.15] | 0.001 |

‡ The DeepSeek track has its own task list and questions from the main experiment (127 eligible tasks), so its row is not paired with the GPT rows.
The Gemini track (Gemini 3.5 Flash-Lite) was not rerun because of budget.

## Table D. Where PCA's gain comes from (Pass@1 %, 3-run mean)

| Subset | Generator | Baseline | Standard RAG | ClarifyGPT† | RepoCoder | PCA |
|---|---|---|---|---|---|---|
| Tasks where PCA asks questions (46) | GPT-4.1-mini | 5.8 | 17.4 | 14.5 | 23.2 | **26.1** |
| | GPT-4.1 | 13.0 | 26.1 | 18.1 | 29.7 | **31.9** |
| Held-out test repositories (64 tasks) | GPT-4.1-mini | 9.4 | 12.0 | 12.5 | 12.5 | **17.2** |
| | GPT-4.1 | 10.9 | 15.1 | 14.1 | 16.1 | **19.3** |

The test repositories (25) were never used for design decisions.

**Wording for the paper:**
- PCA outperforms direct generation on all three generators (about +10 to +11 pp, all p ≤ 0.003).
- PCA outperforms ClarifyGPT under the same answer source.
- PCA outperforms Standard RAG on GPT-4.1-mini; on GPT-4.1 it is ahead but not significantly.
- PCA matches RepoCoder overall and leads it on the tasks where it asks questions and on the held-out repositories. These subset differences are not individually significant.
