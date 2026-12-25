# Seed ensembles, fusion and bootstrap CIs (all thresholds tuned on validation only)

Runs: verified_runs/combined_20261224_193914_with_unixcoder
Labels: new. Bootstrap: 2000 resamples of the 301 test prompts.

## all (n = 301)

| Method | Macro-F1 | ± SD (seeds) | 95% CI (ens, all prompts) | F1 F/P/D/C |
|---|---|---|---|---|
| unixcoder+pool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [ens] | 0.680 |  | 0.634–0.721 | 0.63/0.56/0.61/0.92 |
| unixcoder+pool+pw+es+soft+freeze+ht+tag+pst [ens] | 0.679 |  | 0.629–0.719 | 0.63/0.58/0.60/0.91 |
| codebert+pool+pw+es+soft+freeze+ht+tag+pst [ens] | 0.675 |  | 0.628–0.717 | 0.65/0.59/0.57/0.90 |
| codebert+synth [ens] | 0.666 |  | 0.620–0.707 | 0.65/0.47/0.62/0.93 |
| codebert+pool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [ens] | 0.665 |  | 0.619–0.708 | 0.65/0.51/0.58/0.92 |
| codebert+pool [ens] | 0.661 |  | 0.611–0.706 | 0.66/0.41/0.64/0.93 |
| codebert+pool+pw+es [ens] | 0.657 |  | 0.607–0.699 | 0.65/0.45/0.63/0.90 |
| unixcoder+pool+pw+es+soft+freeze+ht+tag+pst [mean of seeds] | 0.655 | 0.014 |  | 0.64/0.51/0.56/0.90 |
| codebert+synth+pw+es [ens] | 0.651 |  | 0.605–0.693 | 0.66/0.44/0.60/0.90 |
| codebert+pool [mean of seeds] | 0.637 | 0.002 |  | 0.62/0.41/0.61/0.92 |
| unixcoder+pool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [mean of seeds] | 0.636 | 0.018 |  | 0.63/0.45/0.54/0.92 |
| codebert+pool+pw+es+soft+freeze+ht+tag+pst [mean of seeds] | 0.633 | 0.040 |  | 0.61/0.50/0.53/0.89 |
| codebert+pool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [mean of seeds] | 0.631 | 0.035 |  | 0.63/0.47/0.52/0.90 |
| tfidf+synth [ens] | 0.630 |  | 0.582–0.675 | 0.62/0.42/0.58/0.90 |
| codebert+pool+pw+es [mean of seeds] | 0.623 | 0.031 |  | 0.63/0.42/0.56/0.88 |
| codebert+synth [mean of seeds] | 0.622 | 0.012 |  | 0.61/0.40/0.57/0.90 |
| codebert+synth+pw+es [mean of seeds] | 0.619 | 0.004 |  | 0.64/0.39/0.54/0.91 |
| codebert+pw+es [ens] | 0.618 |  | 0.567–0.662 | 0.60/0.45/0.54/0.89 |
| codebert [ens] | 0.618 |  | 0.573–0.659 | 0.60/0.41/0.56/0.90 |
| tfidf+pool [ens] | 0.616 |  | 0.566–0.662 | 0.62/0.41/0.54/0.89 |
| tfidf+pool+pst [ens] | 0.609 |  | 0.562–0.653 | 0.62/0.42/0.50/0.89 |
| tfidf+pst [ens] | 0.607 |  | 0.563–0.647 | 0.60/0.40/0.52/0.91 |
| tfidf+pool [mean of seeds] | 0.601 | 0.011 |  | 0.61/0.39/0.51/0.90 |
| tfidf [ens] | 0.597 |  | 0.551–0.637 | 0.58/0.40/0.49/0.91 |
| codebert+pw+es [mean of seeds] | 0.595 | 0.013 |  | 0.59/0.39/0.52/0.89 |
| tfidf [mean of seeds] | 0.593 | 0.021 |  | 0.59/0.38/0.51/0.90 |
| tfidf+synth [mean of seeds] | 0.589 | 0.008 |  | 0.60/0.31/0.56/0.89 |
| tfidf+pool+pst [mean of seeds] | 0.583 | 0.016 |  | 0.60/0.35/0.48/0.90 |
| codebert [mean of seeds] | 0.576 | 0.005 |  | 0.59/0.33/0.50/0.89 |
| tfidf+pst [mean of seeds] | 0.575 | 0.021 |  | 0.59/0.35/0.47/0.90 |
| source [mean of seeds] | 0.562 | 0.002 |  | 0.59/0.30/0.47/0.89 |
| source [ens] | 0.555 |  | 0.524–0.586 | 0.58/0.30/0.44/0.89 |
| predict every type [mean of seeds] | 0.526 | 0.000 |  | 0.57/0.22/0.42/0.89 |
| predict every type [ens] | 0.526 |  | 0.497–0.555 | 0.57/0.22/0.42/0.89 |

## coderEval (n = 192)

| Method | Macro-F1 | ± SD (seeds) | 95% CI (ens, all prompts) | F1 F/P/D/C |
|---|---|---|---|---|
| unixcoder+pool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [ens] | 0.729 |  |  | 0.74/0.59/0.72/0.86 |
| unixcoder+pool+pw+es+soft+freeze+ht+tag+pst [ens] | 0.726 |  |  | 0.71/0.63/0.72/0.85 |
| codebert+pool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [ens] | 0.721 |  |  | 0.75/0.53/0.73/0.87 |
| unixcoder+pool+pw+es+soft+freeze+ht+tag+pst [mean of seeds] | 0.718 | 0.006 |  | 0.73/0.59/0.70/0.85 |
| codebert+pool+pw+es+soft+freeze+ht+tag+pst [ens] | 0.718 |  |  | 0.71/0.61/0.71/0.84 |
| unixcoder+pool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [mean of seeds] | 0.709 | 0.009 |  | 0.74/0.54/0.68/0.87 |
| codebert+synth [ens] | 0.701 |  |  | 0.72/0.49/0.71/0.88 |
| codebert+pool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [mean of seeds] | 0.699 | 0.020 |  | 0.74/0.55/0.66/0.85 |
| codebert+pool [ens] | 0.695 |  |  | 0.74/0.43/0.71/0.89 |
| codebert+pool+pw+es [ens] | 0.686 |  |  | 0.75/0.47/0.69/0.84 |
| codebert+pool+pw+es+soft+freeze+ht+tag+pst [mean of seeds] | 0.684 | 0.041 |  | 0.69/0.55/0.67/0.82 |
| codebert+synth+pw+es [ens] | 0.680 |  |  | 0.73/0.45/0.69/0.84 |
| codebert+pool [mean of seeds] | 0.666 | 0.007 |  | 0.69/0.43/0.68/0.87 |
| codebert+synth+pw+es [mean of seeds] | 0.657 | 0.015 |  | 0.73/0.42/0.63/0.85 |
| tfidf+synth [ens] | 0.655 |  |  | 0.70/0.44/0.64/0.84 |
| codebert+synth [mean of seeds] | 0.655 | 0.011 |  | 0.69/0.43/0.66/0.84 |
| tfidf+pool [ens] | 0.654 |  |  | 0.75/0.43/0.62/0.82 |
| tfidf+pool+pst [ens] | 0.650 |  |  | 0.74/0.45/0.60/0.82 |
| codebert+pool+pw+es [mean of seeds] | 0.650 | 0.039 |  | 0.72/0.44/0.63/0.81 |
| tfidf+pst [ens] | 0.645 |  |  | 0.71/0.42/0.59/0.86 |
| tfidf+pool [mean of seeds] | 0.644 | 0.005 |  | 0.72/0.42/0.60/0.84 |
| codebert [ens] | 0.639 |  |  | 0.68/0.42/0.62/0.83 |
| tfidf+pool+pst [mean of seeds] | 0.637 | 0.007 |  | 0.71/0.42/0.58/0.84 |
| tfidf [ens] | 0.630 |  |  | 0.69/0.42/0.56/0.85 |
| codebert+pw+es [ens] | 0.629 |  |  | 0.65/0.47/0.58/0.83 |
| tfidf [mean of seeds] | 0.627 | 0.019 |  | 0.69/0.41/0.58/0.83 |
| tfidf+pst [mean of seeds] | 0.626 | 0.020 |  | 0.69/0.41/0.57/0.84 |
| tfidf+synth [mean of seeds] | 0.615 | 0.007 |  | 0.68/0.33/0.63/0.82 |
| codebert+pw+es [mean of seeds] | 0.611 | 0.013 |  | 0.65/0.41/0.57/0.82 |
| codebert [mean of seeds] | 0.597 | 0.007 |  | 0.66/0.34/0.57/0.81 |
| predict every type [mean of seeds] | 0.575 | 0.000 |  | 0.65/0.31/0.52/0.83 |
| source [mean of seeds] | 0.575 | 0.000 |  | 0.65/0.31/0.52/0.83 |
| source [ens] | 0.575 |  |  | 0.65/0.31/0.52/0.83 |
| predict every type [ens] | 0.575 |  |  | 0.65/0.31/0.52/0.83 |

## swe-bench (n = 109)

| Method | Macro-F1 | ± SD (seeds) | 95% CI (ens, all prompts) | F1 F/P/D/C |
|---|---|---|---|---|
| codebert+pool [ens] | 0.430 |  |  | 0.44/0.00/0.30/0.98 |
| codebert+pool [mean of seeds] | 0.417 | 0.017 |  | 0.43/0.00/0.26/0.98 |
| tfidf+synth [ens] | 0.415 |  |  | 0.42/0.00/0.26/0.99 |
| predict every type [mean of seeds] | 0.415 | 0.000 |  | 0.42/0.05/0.20/0.99 |
| predict every type [ens] | 0.415 |  |  | 0.42/0.05/0.20/0.99 |
| codebert+synth+pw+es [ens] | 0.412 |  |  | 0.48/0.00/0.19/0.99 |
| tfidf+synth [mean of seeds] | 0.412 | 0.013 |  | 0.39/0.05/0.23/0.99 |
| codebert+synth [ens] | 0.411 |  |  | 0.46/0.00/0.19/0.99 |
| unixcoder+pool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [ens] | 0.409 |  |  | 0.40/0.00/0.26/0.99 |
| codebert+pool+pw+es [ens] | 0.407 |  |  | 0.36/0.00/0.29/0.99 |
| unixcoder+pool+pw+es+soft+freeze+ht+tag+pst [mean of seeds] | 0.400 | 0.009 |  | 0.42/0.00/0.20/0.98 |
| codebert+pool+pw+es+soft+freeze+ht+tag+pst [ens] | 0.399 |  |  | 0.43/0.00/0.18/0.98 |
| tfidf+pst [ens] | 0.398 |  |  | 0.34/0.00/0.26/0.99 |
| unixcoder+pool+pw+es+soft+freeze+ht+tag+pst [ens] | 0.398 |  |  | 0.41/0.00/0.20/0.99 |
| codebert+synth [mean of seeds] | 0.392 | 0.030 |  | 0.43/0.00/0.16/0.98 |
| codebert+pw+es [ens] | 0.391 |  |  | 0.46/0.00/0.12/0.99 |
| codebert+pool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [mean of seeds] | 0.390 | 0.008 |  | 0.38/0.02/0.19/0.97 |
| source [ens] | 0.388 |  |  | 0.35/0.00/0.22/0.99 |
| codebert+pool+pw+es [mean of seeds] | 0.388 | 0.018 |  | 0.39/0.00/0.18/0.98 |
| unixcoder+pool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [mean of seeds] | 0.388 | 0.005 |  | 0.37/0.02/0.18/0.98 |
| codebert+synth+pw+es [mean of seeds] | 0.387 | 0.027 |  | 0.43/0.00/0.13/0.99 |
| codebert+pool+pw+es+soft+freeze+ht+tag+pst [mean of seeds] | 0.387 | 0.010 |  | 0.36/0.04/0.17/0.98 |
| tfidf+pool+pst [mean of seeds] | 0.386 | 0.013 |  | 0.35/0.01/0.19/0.98 |
| codebert+pool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [ens] | 0.385 |  |  | 0.40/0.00/0.15/0.99 |
| tfidf+pool+pst [ens] | 0.381 |  |  | 0.35/0.00/0.19/0.99 |
| tfidf+pst [mean of seeds] | 0.377 | 0.006 |  | 0.34/0.01/0.18/0.98 |
| tfidf [mean of seeds] | 0.369 | 0.038 |  | 0.33/0.02/0.14/0.99 |
| tfidf+pool [ens] | 0.364 |  |  | 0.27/0.00/0.20/0.99 |
| codebert+pw+es [mean of seeds] | 0.362 | 0.026 |  | 0.39/0.00/0.07/0.99 |
| tfidf+pool [mean of seeds] | 0.361 | 0.020 |  | 0.28/0.04/0.14/0.98 |
| codebert [mean of seeds] | 0.359 | 0.014 |  | 0.41/0.00/0.04/0.98 |
| codebert [ens] | 0.348 |  |  | 0.40/0.00/0.00/0.99 |
| source [mean of seeds] | 0.334 | 0.035 |  | 0.19/0.00/0.16/0.99 |
| tfidf [ens] | 0.326 |  |  | 0.32/0.00/0.00/0.99 |

## Paired bootstrap: pre-declared main = codebert+pool+pw+es+soft+freeze+ht+tag+pst [ens] (all prompts)

| Compared with | Δ macro-F1 (main − other) | 95% CI | p (main not better) |
|---|---|---|---|
| codebert [ens] | +0.057 | +0.009 to +0.104 | 0.011 |
| codebert+pool [ens] | +0.014 | -0.025 to +0.056 | 0.249 |
| codebert+pool+pw+es [ens] | +0.018 | -0.022 to +0.059 | 0.216 |
| codebert+pool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [ens] | +0.009 | -0.017 to +0.038 | 0.272 |
| codebert+pw+es [ens] | +0.056 | +0.011 to +0.106 | 0.006 |
| codebert+synth [ens] | +0.009 | -0.031 to +0.050 | 0.341 |
| codebert+synth+pw+es [ens] | +0.023 | -0.020 to +0.067 | 0.147 |
| predict every type [ens] | +0.149 | +0.106 to +0.191 | 0.000 |
| source [ens] | +0.119 | +0.077 to +0.161 | 0.000 |
| tfidf [ens] | +0.078 | +0.033 to +0.125 | 0.000 |
| tfidf+pool [ens] | +0.058 | +0.015 to +0.100 | 0.001 |
| tfidf+pool+pst [ens] | +0.066 | +0.025 to +0.104 | 0.000 |
| tfidf+pst [ens] | +0.068 | +0.025 to +0.112 | 0.001 |
| tfidf+synth [ens] | +0.044 | -0.003 to +0.093 | 0.033 |
| unixcoder+pool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [ens] | -0.005 | -0.034 to +0.022 | 0.664 |
| unixcoder+pool+pw+es+soft+freeze+ht+tag+pst [ens] | -0.004 | -0.035 to +0.027 | 0.613 |
