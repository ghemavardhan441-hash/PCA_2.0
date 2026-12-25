# Why the PCA gain is +4.9 pp and what moves it (diagnosis, 25 Dec 2026)

Design decisions from here on use only the DEV split: the 8 repositories examined in the regression analysis
(`data/dev_repositories.txt`; 193 eligible task-model pairs). The other 25 repositories (TEST) are untouched.

## Root causes found

1. **14% of tasks cannot pass at all.** The reference implementation itself fails the Docker harness on 25 of 179 tasks
   (`outputs/diag/reference_all.jsonl_out.jsonl`). From now on report "eligible tasks" (reference passes), as the TA plan asks.
2. **75% of task-model pairs never pass in any condition, even with oracle answers.** By level, the baseline passes 0.5% of
   project_runnable, 7% of class_runnable and 15% of file_runnable tasks. Sampled baseline failures (36): 15 wrong behaviour,
   8 TypeError (6 wrong signature), 3 AttributeError, 2 NameError (missing import).
3. **The missing signature is NOT the bottleneck.** Giving the CoderEval signature to both prompts (GPT, 1 run): baseline
   9.65 → 9.87, PCA 14.04 → 14.47. Gain unchanged.
4. **The bottleneck is repository context.** Most tasks call helpers, attributes and classes of their own file. The PCA
   prompt shows at most one 600-character snippet per ambiguity type, usually from another file.

## Experiment on DEV: target-file skeleton

Skeleton = the file that will contain the target, from the harness snapshot, target removed: imports, module constants,
class header + __init__ + sibling method signatures (or sibling top-level signatures). No body except __init__; leak check
against the reference (`experiments/v3/skeleton.py`). 2 runs x 3 models, dev split only.

| Condition (dev, eligible) | DeepSeek | GPT-4.1-mini | Gemini | Pooled |
|---|---|---|---|---|
| Baseline (3 runs) | 16.40 | 11.98 | 18.18 | 15.54 |
| PCA, submitted design (3 runs) | 21.69 | 19.27 | 28.79 | 23.32 |
| PCA v2 (grounded answers) (3 runs) | 13.23 | 21.88 | 23.23 | 19.52 |
| **File context only** (skeleton, no Q&A, no snippets) (2 runs) | 41.27 | 31.25 | 38.64 | **37.05** |
| PCA v3 = v2 + skeleton (2 runs) | 43.65 | 33.59 | 35.61 | 37.56 |

**Conclusion.** Almost the whole possible gain comes from showing the target's own file. With that context present, the
typed questions and repository-grounded answers add about +0.5 pp. A reviewer-run "Standard RAG"/file-context baseline
(required by the TA plan, E1) would therefore beat the submitted PCA design by a wide margin.

**Memorisation caveat.** 22% of v3 passes are verbatim copies of the reference (similarity >= 0.9; baseline passes 4%), e.g.
cachetools `lru_cache`, `ttl_cache`, krake `validate_key`. The skeleton's file path and helper names let the models recall
popular open-source code. This inflates every method that shows file context and must be reported as a threat to validity.

**Structural limit of the simulated developer.** The answerer only knows what is in the (masked) repository. Anything it can
say could also be shown to the generator directly, so its answers can only help by focusing that information. The value a
real developer adds (intent not written anywhere) is what the oracle answers approximate.

## In-scope candidates (no file skeleton), DEV split, pre-registered rule in V4_DECISION_RULE.md

| Condition (dev, eligible, pooled 3 models) | Pass@1 | fixed / broken per run |
|---|---|---|
| Baseline (3 runs) | 15.54 | |
| **PCA, submitted design (3 runs)** | **23.32** | 28/7, 21/8, 21/10 |
| v4a: answers from gpt-4.1 (2 runs) | 19.43 | 22/12, 20/14 |
| v4r: requirement refinement of the Q&A (2 runs) | 22.28 | 22/8, 22/9 |
| v4ar: both (2 runs) | 20.73 | 24/12, 18/9 |
| v2: grounded answers + snapshot index (3 runs) | 19.52 | |

None beats the submitted design, so by the rule it stays. A stronger simulated developer hurts DeepSeek most (21.7 -> 11.9).

## The submitted design on eligible tasks (reference passes; 154 tasks, 391 task-model pairs)

Baseline 12.87 -> PCA 18.24 (+5.4 pp, +42% relative, 3-run means). Oracle answers 22.76 (+9.9 pp). Self-clarification 12.53,
retrieval only 15.86, Q&A only 14.58, no detector 17.39 (run 1). By split: dev 15.54 -> 23.32 (+7.8), test (25 repositories
never used for any design decision) 10.27 -> 13.30 (+3.0; 18 fixed / 0 broken over three runs).
