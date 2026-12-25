# Stage 1 paper tables (ambiguity detection)

All numbers: 301 real prompts (192 CoderEval, 109 SWE-bench), labels = majority of three LLM annotators under the documented annotation rules, macro-F1 over the four types. Trained detectors: grouped 5-fold CV by task, 3 seeds averaged, thresholds from validation folds only. 95% CI: 2,000 bootstrap resamples of the 301 prompts. Human columns: 100-prompt check labelled independently by two annotators with the same rules.

## Table 1. Detector comparison

| Detector | Macro-F1 (all 301) | 95% CI | CoderEval | SWE-bench | SWE-bench, 3 types† | vs human A | vs human B | vs cells A = B |
|---|---|---|---|---|---|---|---|---|
| **Ours: UniXcoder detector (+ pools, + training refinements)** | 0.716 | 0.668–0.756 | 0.739 | 0.476 | 0.634 | 0.633 | 0.667 | 0.683 |
| CodeBERT + UniXcoder fusion | 0.716 | 0.669–0.756 | 0.747 | 0.437 | 0.583 | 0.632 | 0.632 | 0.652 |
| CodeBERT detector, same recipe without SWE pool (submitted backbone) | 0.675 | 0.628–0.717 | 0.718 | 0.399 | 0.532 | 0.603 | 0.613 | 0.620 |
| TF-IDF + logistic regression (+ same pools) | 0.621 | 0.574–0.663 | 0.649 | 0.373 | 0.497 | 0.552 | 0.585 | 0.582 |
| DeepSeek V4.1 Flash, zero-shot | 0.627 | 0.587–0.665 | 0.670 | 0.426 | 0.525 | 0.587 | 0.553 | 0.583 |
| GPT-4.1-mini, zero-shot | 0.581 | 0.546–0.613 | 0.623 | 0.442 | 0.558 | 0.513 | 0.522 | 0.507 |
| Gemini Flash (served as 3.5-flash-lite), zero-shot (14 failed calls counted as 'no type') | 0.556 | 0.524–0.586 | 0.602 | 0.435 | 0.547 | 0.454 | 0.497 | 0.450 |
| Benchmark-only baseline (source → type rates) | 0.555 | 0.524–0.586 | 0.575 | 0.388 | 0.518 | 0.475 | 0.527 | 0.468 |
| Predict every type | 0.526 | 0.497–0.555 | 0.575 | 0.415 | 0.535 | 0.461 | 0.519 | 0.455 |
| *Human B as a detector of human A (agreement ceiling)* | | | | | | *0.761* | | |

† Functional, Dependency, Contextual; Parametric is left out because SWE-bench has only 3 positive prompts (it is kept in every other column).

Paired bootstrap, ours minus other (Δ macro-F1 on all 301, 95% CI, one-sided p):

- vs CodeBERT detector: +0.042 (+0.008 to +0.076), p = 0.011
- vs CodeBERT + UniXcoder fusion: -0.000 (-0.028 to +0.026), p = 0.504
- vs TF-IDF: +0.095 (+0.049 to +0.139), p = 0.000
- vs DeepSeek V4.1 Flash zero-shot: +0.089 (+0.036 to +0.139), p = 0.001
- vs GPT-4.1-mini zero-shot: +0.135 (+0.088 to +0.181), p = 0.000
- vs Predict every type: +0.190 (+0.145 to +0.234), p = 0.000

## Table 2. Ablation (trained detectors, same CV folds)

| Configuration | Macro-F1 (all) | CoderEval | SWE-bench | SWE-bench, 3 types | F1 F / P / D / C |
|---|---|---|---|---|---|
| TF-IDF + logistic regression | 0.597 | 0.630 | 0.326 | 0.435 | 0.58 / 0.40 / 0.49 / 0.91 |
| CodeBERT, 301 prompts only | 0.618 | 0.639 | 0.348 | 0.464 | 0.60 / 0.41 / 0.56 / 0.90 |
| + 530 synthetic prompts | 0.666 | 0.701 | 0.411 | 0.548 | 0.65 / 0.47 / 0.62 / 0.93 |
| + 1,090 real CoderEval pool prompts (instead of synthetic) | 0.661 | 0.695 | 0.430 | 0.573 | 0.66 / 0.41 / 0.64 / 0.93 |
| + class weights, early stopping | 0.657 | 0.686 | 0.407 | 0.543 | 0.65 / 0.45 / 0.63 / 0.90 |
| + soft labels, partial freezing, head+tail input, benchmark tag, per-benchmark thresholds | 0.675 | 0.718 | 0.399 | 0.532 | 0.65 / 0.59 / 0.57 / 0.90 |
| + 724 SWE-bench (Django) pool issues | 0.662 | 0.703 | 0.403 | 0.538 | 0.67 / 0.53 / 0.57 / 0.88 |
| UniXcoder backbone, same recipe without SWE pool | 0.679 | 0.726 | 0.398 | 0.530 | 0.63 / 0.58 / 0.60 / 0.91 |
| **UniXcoder backbone + SWE pool (ours)** | 0.716 | 0.739 | 0.476 | 0.634 | 0.69 / 0.57 / 0.70 / 0.91 |

## Table 3. Per-type F1 (all 301) and label prevalence

| Type | Positives (CoderEval / SWE-bench) | Ours | CodeBERT | TF-IDF | DeepSeek zero-shot | Predict every type |
|---|---|---|---|---|---|---|
| Functional | 92 / 29 | 0.69 | 0.65 | 0.63 | 0.66 | 0.57 |
| Parametric | 35 / 3 | 0.57 | 0.59 | 0.41 | 0.40 | 0.22 |
| Dependency | 67 / 12 | 0.70 | 0.57 | 0.55 | 0.55 | 0.42 |
| Contextual | 135 / 106 | 0.91 | 0.90 | 0.90 | 0.91 | 0.89 |
