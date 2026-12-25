# Final Stage 1 detector table (301 real prompts, grouped 5-fold CV by task, 3 seeds, thresholds from validation only)

| Detector | All 301 | 95% CI | CoderEval (192) | SWE-bench (109) | SWE-bench 3-type (F/D/C) | F1 F/P/D/C (all) | vs human A | vs human B | vs A=B cells |
|---|---|---|---|---|---|---|---|---|---|
| CodeBERT main (pre-declared) | 0.675 | 0.628–0.717 | 0.718 | 0.399 | 0.532 | 0.65/0.59/0.57/0.90 | 0.603 | 0.613 | 0.620 |
| CodeBERT + SWE pool | 0.662 | 0.615–0.704 | 0.703 | 0.403 | 0.538 | 0.67/0.53/0.57/0.88 | 0.578 | 0.628 | 0.621 |
| UniXcoder | 0.679 | 0.630–0.720 | 0.726 | 0.398 | 0.530 | 0.63/0.58/0.60/0.91 | 0.644 | 0.610 | 0.653 |
| UniXcoder + SWE pool | 0.716 | 0.668–0.757 | 0.739 | 0.476 | 0.634 | 0.69/0.57/0.70/0.91 | 0.633 | 0.667 | 0.683 |
| CodeBERT + UniXcoder (both + SWE pool) | 0.698 | 0.652–0.738 | 0.726 | 0.437 | 0.583 | 0.68/0.59/0.64/0.89 | 0.601 | 0.611 | 0.619 |
| CodeBERT main + UniXcoder + SWE pool | 0.716 | 0.672–0.756 | 0.747 | 0.437 | 0.583 | 0.69/0.62/0.66/0.89 | 0.632 | 0.632 | 0.652 |
| CodeBERT + pool (plain) | 0.661 | 0.610–0.706 | 0.695 | 0.430 | 0.573 | 0.66/0.41/0.64/0.93 | 0.601 | 0.615 | 0.639 |
| TF-IDF + pool | 0.616 | 0.567–0.660 | 0.654 | 0.364 | 0.486 | 0.62/0.41/0.54/0.89 | 0.562 | 0.578 | 0.591 |
| TF-IDF + pool + SWE pool | 0.621 | 0.572–0.664 | 0.649 | 0.373 | 0.497 | 0.63/0.41/0.55/0.90 | 0.552 | 0.585 | 0.582 |
| Source only | 0.555 | 0.524–0.585 | 0.575 | 0.388 | 0.518 | 0.58/0.30/0.44/0.89 | 0.475 | 0.527 | 0.468 |
| Predict every type | 0.526 | 0.499–0.551 | 0.575 | 0.415 | 0.535 | 0.57/0.22/0.42/0.89 | 0.461 | 0.519 | 0.455 |
| reference: human B as detector of human A | | | | | | | 0.761 | | |

## Paired bootstrap on all 301 (2000 resamples, same resamples for both)

| A | B | Δ (A − B) | 95% CI | p (A not better) |
|---|---|---|---|---|
| UniXcoder + SWE pool | CodeBERT main (pre-declared) | +0.042 | +0.010 to +0.076 | 0.011 |
| CodeBERT + UniXcoder (both + SWE pool) | CodeBERT main (pre-declared) | +0.024 | -0.001 to +0.051 | 0.034 |
| CodeBERT + UniXcoder (both + SWE pool) | UniXcoder + SWE pool | -0.018 | -0.043 to +0.008 | 0.908 |
| CodeBERT main + UniXcoder + SWE pool | CodeBERT main (pre-declared) | +0.042 | +0.020 to +0.065 | 0.000 |
| CodeBERT + SWE pool | CodeBERT main (pre-declared) | -0.013 | -0.045 to +0.019 | 0.781 |
| CodeBERT main (pre-declared) | TF-IDF + pool | +0.058 | +0.019 to +0.099 | 0.003 |
| UniXcoder + SWE pool | TF-IDF + pool + SWE pool | +0.095 | +0.052 to +0.139 | 0.000 |
