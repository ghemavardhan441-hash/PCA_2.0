# Seed ensembles, fusion and bootstrap CIs (all thresholds tuned on validation only)

Runs: /home/gudahvr_iitp/PCA_2.O/outputs/param_swepool_final/run_20261224_231241
Labels: new. Bootstrap: 2000 resamples of the 301 test prompts.

## all (n = 301)

| Method | Macro-F1 | ± SD (seeds) | 95% CI (ens, all prompts) | F1 F/P/D/C |
|---|---|---|---|---|
| unixcoder+pool+swepool+pw+es+soft+freeze+ht+tag+pst [ens] | 0.716 |  | 0.668–0.756 | 0.69/0.57/0.70/0.91 |
| unixcoder+pool+swepool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [ens] | 0.680 |  | 0.633–0.722 | 0.64/0.53/0.63/0.92 |
| unixcoder+pool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [ens] | 0.680 |  | 0.634–0.721 | 0.63/0.56/0.61/0.92 |
| unixcoder+pool+pw+es+soft+freeze+ht+tag+pst [ens] | 0.679 |  | 0.629–0.719 | 0.63/0.58/0.60/0.91 |
| codebert+pool+pw+es+soft+freeze+ht+tag+pst [ens] | 0.675 |  | 0.628–0.717 | 0.65/0.59/0.57/0.90 |
| codebert+pool+swepool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [ens] | 0.674 |  | 0.627–0.715 | 0.66/0.53/0.60/0.90 |
| unixcoder+pool+swepool+pw+es+soft+freeze+ht+tag+pst [mean of seeds] | 0.670 | 0.018 |  | 0.64/0.50/0.64/0.90 |
| codebert+pool & tfidf+pool [ens] | 0.669 |  | 0.618–0.713 | 0.66/0.42/0.68/0.92 |
| codebert+pool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [ens] | 0.665 |  | 0.619–0.708 | 0.65/0.51/0.58/0.92 |
| codebert+pool+swepool+pw+es+soft+freeze+ht+tag+pst [ens] | 0.662 |  | 0.613–0.704 | 0.67/0.53/0.57/0.88 |
| codebert+pool [ens] | 0.661 |  | 0.611–0.706 | 0.66/0.41/0.64/0.93 |
| codebert+pool+pw+es [ens] | 0.657 |  | 0.607–0.699 | 0.65/0.45/0.63/0.90 |
| unixcoder+pool+pw+es+soft+freeze+ht+tag+pst [mean of seeds] | 0.655 | 0.014 |  | 0.64/0.51/0.56/0.90 |
| unixcoder+pool+swepool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [mean of seeds] | 0.645 | 0.020 |  | 0.65/0.42/0.60/0.92 |
| codebert+pool & tfidf+pool [mean of seeds] | 0.638 | 0.006 |  | 0.63/0.39/0.62/0.92 |
| codebert+pool [mean of seeds] | 0.637 | 0.002 |  | 0.62/0.41/0.61/0.92 |
| unixcoder+pool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [mean of seeds] | 0.636 | 0.018 |  | 0.63/0.45/0.54/0.92 |
| codebert+pool+pw+es+soft+freeze+ht+tag+pst [mean of seeds] | 0.633 | 0.040 |  | 0.61/0.50/0.53/0.89 |
| codebert+pool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [mean of seeds] | 0.631 | 0.035 |  | 0.63/0.47/0.52/0.90 |
| tfidf+synth [ens] | 0.630 |  | 0.582–0.675 | 0.62/0.42/0.58/0.90 |
| codebert+pool+swepool+pw+es+soft+freeze+ht+tag+pst [mean of seeds] | 0.629 | 0.017 |  | 0.64/0.46/0.54/0.88 |
| codebert+pool+pw+es [mean of seeds] | 0.623 | 0.031 |  | 0.63/0.42/0.56/0.88 |
| tfidf+pool+swepool [ens] | 0.621 |  | 0.574–0.663 | 0.63/0.41/0.55/0.90 |
| codebert+pool+swepool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [mean of seeds] | 0.620 | 0.018 |  | 0.64/0.40/0.54/0.89 |
| tfidf+pool [ens] | 0.616 |  | 0.566–0.662 | 0.62/0.41/0.54/0.89 |
| tfidf+pool+pst [ens] | 0.609 |  | 0.562–0.653 | 0.62/0.42/0.50/0.89 |
| tfidf+pst [ens] | 0.607 |  | 0.563–0.647 | 0.60/0.40/0.52/0.91 |
| tfidf+pool+swepool+pst [ens] | 0.606 |  | 0.560–0.649 | 0.61/0.41/0.51/0.90 |
| tfidf+pool+swepool [mean of seeds] | 0.604 | 0.016 |  | 0.61/0.39/0.52/0.90 |
| tfidf+pool [mean of seeds] | 0.601 | 0.011 |  | 0.61/0.39/0.51/0.90 |
| tfidf [ens] | 0.597 |  | 0.551–0.637 | 0.58/0.40/0.49/0.91 |
| tfidf [mean of seeds] | 0.593 | 0.021 |  | 0.59/0.38/0.51/0.90 |
| tfidf+synth [mean of seeds] | 0.589 | 0.008 |  | 0.60/0.31/0.56/0.89 |
| tfidf+pool+swepool+pst [mean of seeds] | 0.588 | 0.016 |  | 0.59/0.38/0.49/0.90 |
| tfidf+pool+pst [mean of seeds] | 0.583 | 0.016 |  | 0.60/0.35/0.48/0.90 |
| tfidf+pst [mean of seeds] | 0.575 | 0.021 |  | 0.59/0.35/0.47/0.90 |
| source [mean of seeds] | 0.562 | 0.002 |  | 0.59/0.30/0.47/0.89 |
| source [ens] | 0.555 |  | 0.524–0.586 | 0.58/0.30/0.44/0.89 |
| predict every type [mean of seeds] | 0.526 | 0.000 |  | 0.57/0.22/0.42/0.89 |
| predict every type [ens] | 0.526 |  | 0.497–0.555 | 0.57/0.22/0.42/0.89 |

## coderEval (n = 192)

| Method | Macro-F1 | ± SD (seeds) | 95% CI (ens, all prompts) | F1 F/P/D/C |
|---|---|---|---|---|
| unixcoder+pool+swepool+pw+es+soft+freeze+ht+tag+pst [ens] | 0.739 |  |  | 0.73/0.59/0.77/0.86 |
| unixcoder+pool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [ens] | 0.729 |  |  | 0.74/0.59/0.72/0.86 |
| codebert+pool+swepool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [ens] | 0.729 |  |  | 0.78/0.56/0.74/0.85 |
| unixcoder+pool+pw+es+soft+freeze+ht+tag+pst [ens] | 0.726 |  |  | 0.71/0.63/0.72/0.85 |
| unixcoder+pool+swepool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [ens] | 0.724 |  |  | 0.74/0.56/0.72/0.87 |
| codebert+pool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [ens] | 0.721 |  |  | 0.75/0.53/0.73/0.87 |
| unixcoder+pool+pw+es+soft+freeze+ht+tag+pst [mean of seeds] | 0.718 | 0.006 |  | 0.73/0.59/0.70/0.85 |
| codebert+pool+pw+es+soft+freeze+ht+tag+pst [ens] | 0.718 |  |  | 0.71/0.61/0.71/0.84 |
| unixcoder+pool+swepool+pw+es+soft+freeze+ht+tag+pst [mean of seeds] | 0.716 | 0.006 |  | 0.72/0.57/0.73/0.84 |
| unixcoder+pool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [mean of seeds] | 0.709 | 0.009 |  | 0.74/0.54/0.68/0.87 |
| codebert+pool+swepool+pw+es+soft+freeze+ht+tag+pst [ens] | 0.703 |  |  | 0.73/0.56/0.72/0.80 |
| unixcoder+pool+swepool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [mean of seeds] | 0.702 | 0.003 |  | 0.73/0.50/0.70/0.87 |
| codebert+pool & tfidf+pool [ens] | 0.700 |  |  | 0.74/0.44/0.74/0.88 |
| codebert+pool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [mean of seeds] | 0.699 | 0.020 |  | 0.74/0.55/0.66/0.85 |
| codebert+pool [ens] | 0.695 |  |  | 0.74/0.43/0.71/0.89 |
| codebert+pool+pw+es [ens] | 0.686 |  |  | 0.75/0.47/0.69/0.84 |
| codebert+pool+pw+es+soft+freeze+ht+tag+pst [mean of seeds] | 0.684 | 0.041 |  | 0.69/0.55/0.67/0.82 |
| codebert+pool+swepool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [mean of seeds] | 0.683 | 0.011 |  | 0.74/0.48/0.68/0.83 |
| codebert+pool+swepool+pw+es+soft+freeze+ht+tag+pst [mean of seeds] | 0.678 | 0.013 |  | 0.71/0.51/0.68/0.81 |
| codebert+pool & tfidf+pool [mean of seeds] | 0.670 | 0.012 |  | 0.72/0.42/0.68/0.87 |
| codebert+pool [mean of seeds] | 0.666 | 0.007 |  | 0.69/0.43/0.68/0.87 |
| tfidf+synth [ens] | 0.655 |  |  | 0.70/0.44/0.64/0.84 |
| tfidf+pool [ens] | 0.654 |  |  | 0.75/0.43/0.62/0.82 |
| tfidf+pool+pst [ens] | 0.650 |  |  | 0.74/0.45/0.60/0.82 |
| codebert+pool+pw+es [mean of seeds] | 0.650 | 0.039 |  | 0.72/0.44/0.63/0.81 |
| tfidf+pool+swepool [ens] | 0.649 |  |  | 0.72/0.42/0.62/0.83 |
| tfidf+pst [ens] | 0.645 |  |  | 0.71/0.42/0.59/0.86 |
| tfidf+pool [mean of seeds] | 0.644 | 0.005 |  | 0.72/0.42/0.60/0.84 |
| tfidf+pool+pst [mean of seeds] | 0.637 | 0.007 |  | 0.71/0.42/0.58/0.84 |
| tfidf+pool+swepool+pst [ens] | 0.637 |  |  | 0.71/0.42/0.59/0.83 |
| tfidf+pool+swepool [mean of seeds] | 0.630 | 0.015 |  | 0.69/0.41/0.58/0.83 |
| tfidf [ens] | 0.630 |  |  | 0.69/0.42/0.56/0.85 |
| tfidf [mean of seeds] | 0.627 | 0.019 |  | 0.69/0.41/0.58/0.83 |
| tfidf+pst [mean of seeds] | 0.626 | 0.020 |  | 0.69/0.41/0.57/0.84 |
| tfidf+pool+swepool+pst [mean of seeds] | 0.624 | 0.019 |  | 0.68/0.41/0.57/0.83 |
| tfidf+synth [mean of seeds] | 0.615 | 0.007 |  | 0.68/0.33/0.63/0.82 |
| predict every type [mean of seeds] | 0.575 | 0.000 |  | 0.65/0.31/0.52/0.83 |
| source [mean of seeds] | 0.575 | 0.000 |  | 0.65/0.31/0.52/0.83 |
| source [ens] | 0.575 |  |  | 0.65/0.31/0.52/0.83 |
| predict every type [ens] | 0.575 |  |  | 0.65/0.31/0.52/0.83 |

## swe-bench (n = 109)

| Method | Macro-F1 | ± SD (seeds) | 95% CI (ens, all prompts) | F1 F/P/D/C |
|---|---|---|---|---|
| unixcoder+pool+swepool+pw+es+soft+freeze+ht+tag+pst [ens] | 0.476 |  |  | 0.55/0.00/0.36/0.99 |
| unixcoder+pool+swepool+pw+es+soft+freeze+ht+tag+pst [mean of seeds] | 0.438 | 0.020 |  | 0.45/0.00/0.32/0.98 |
| codebert+pool [ens] | 0.430 |  |  | 0.44/0.00/0.30/0.98 |
| unixcoder+pool+swepool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [mean of seeds] | 0.427 | 0.013 |  | 0.42/0.02/0.29/0.98 |
| unixcoder+pool+swepool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [ens] | 0.423 |  |  | 0.40/0.00/0.31/0.99 |
| codebert+pool [mean of seeds] | 0.417 | 0.017 |  | 0.43/0.00/0.26/0.98 |
| tfidf+synth [ens] | 0.415 |  |  | 0.42/0.00/0.26/0.99 |
| predict every type [mean of seeds] | 0.415 | 0.000 |  | 0.42/0.05/0.20/0.99 |
| predict every type [ens] | 0.415 |  |  | 0.42/0.05/0.20/0.99 |
| tfidf+synth [mean of seeds] | 0.412 | 0.013 |  | 0.39/0.05/0.23/0.99 |
| unixcoder+pool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [ens] | 0.409 |  |  | 0.40/0.00/0.26/0.99 |
| codebert+pool+pw+es [ens] | 0.407 |  |  | 0.36/0.00/0.29/0.99 |
| codebert+pool+swepool+pw+es+soft+freeze+ht+tag+pst [ens] | 0.403 |  |  | 0.48/0.00/0.15/0.99 |
| codebert+pool+swepool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [ens] | 0.402 |  |  | 0.37/0.00/0.25/0.99 |
| codebert+pool+swepool+pw+es+soft+freeze+ht+tag+pst [mean of seeds] | 0.401 | 0.012 |  | 0.43/0.00/0.20/0.98 |
| codebert+pool+swepool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [mean of seeds] | 0.400 | 0.003 |  | 0.38/0.02/0.22/0.98 |
| unixcoder+pool+pw+es+soft+freeze+ht+tag+pst [mean of seeds] | 0.400 | 0.009 |  | 0.42/0.00/0.20/0.98 |
| tfidf+pool+swepool+pst [mean of seeds] | 0.400 | 0.012 |  | 0.37/0.03/0.20/0.99 |
| codebert+pool+pw+es+soft+freeze+ht+tag+pst [ens] | 0.399 |  |  | 0.43/0.00/0.18/0.98 |
| tfidf+pst [ens] | 0.398 |  |  | 0.34/0.00/0.26/0.99 |
| unixcoder+pool+pw+es+soft+freeze+ht+tag+pst [ens] | 0.398 |  |  | 0.41/0.00/0.20/0.99 |
| tfidf+pool+swepool+pst [ens] | 0.395 |  |  | 0.37/0.00/0.23/0.99 |
| codebert+pool & tfidf+pool [ens] | 0.393 |  |  | 0.37/0.00/0.22/0.98 |
| codebert+pool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [mean of seeds] | 0.390 | 0.008 |  | 0.38/0.02/0.19/0.97 |
| codebert+pool & tfidf+pool [mean of seeds] | 0.389 | 0.026 |  | 0.36/0.00/0.22/0.98 |
| source [ens] | 0.388 |  |  | 0.35/0.00/0.22/0.99 |
| codebert+pool+pw+es [mean of seeds] | 0.388 | 0.018 |  | 0.39/0.00/0.18/0.98 |
| unixcoder+pool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [mean of seeds] | 0.388 | 0.005 |  | 0.37/0.02/0.18/0.98 |
| codebert+pool+pw+es+soft+freeze+ht+tag+pst [mean of seeds] | 0.387 | 0.010 |  | 0.36/0.04/0.17/0.98 |
| tfidf+pool+pst [mean of seeds] | 0.386 | 0.013 |  | 0.35/0.01/0.19/0.98 |
| codebert+pool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [ens] | 0.385 |  |  | 0.40/0.00/0.15/0.99 |
| tfidf+pool+pst [ens] | 0.381 |  |  | 0.35/0.00/0.19/0.99 |
| tfidf+pst [mean of seeds] | 0.377 | 0.006 |  | 0.34/0.01/0.18/0.98 |
| tfidf+pool+swepool [ens] | 0.373 |  |  | 0.36/0.00/0.15/0.99 |
| tfidf [mean of seeds] | 0.369 | 0.038 |  | 0.33/0.02/0.14/0.99 |
| tfidf+pool [ens] | 0.364 |  |  | 0.27/0.00/0.20/0.99 |
| tfidf+pool [mean of seeds] | 0.361 | 0.020 |  | 0.28/0.04/0.14/0.98 |
| tfidf+pool+swepool [mean of seeds] | 0.361 | 0.024 |  | 0.32/0.00/0.14/0.99 |
| source [mean of seeds] | 0.334 | 0.035 |  | 0.19/0.00/0.16/0.99 |
| tfidf [ens] | 0.326 |  |  | 0.32/0.00/0.00/0.99 |

## Paired bootstrap: pre-declared main = codebert+pool+pw+es+soft+freeze+ht+tag+pst [ens] (all prompts)

| Compared with | Δ macro-F1 (main − other) | 95% CI | p (main not better) |
|---|---|---|---|
| codebert+pool & tfidf+pool [ens] | +0.006 | -0.032 to +0.046 | 0.395 |
| codebert+pool [ens] | +0.014 | -0.025 to +0.056 | 0.249 |
| codebert+pool+pw+es [ens] | +0.018 | -0.022 to +0.059 | 0.216 |
| codebert+pool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [ens] | +0.009 | -0.017 to +0.038 | 0.272 |
| codebert+pool+swepool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [ens] | +0.000 | -0.029 to +0.030 | 0.499 |
| codebert+pool+swepool+pw+es+soft+freeze+ht+tag+pst [ens] | +0.013 | -0.020 to +0.046 | 0.228 |
| predict every type [ens] | +0.149 | +0.106 to +0.191 | 0.000 |
| source [ens] | +0.119 | +0.077 to +0.161 | 0.000 |
| tfidf [ens] | +0.078 | +0.033 to +0.125 | 0.000 |
| tfidf+pool [ens] | +0.058 | +0.015 to +0.100 | 0.001 |
| tfidf+pool+pst [ens] | +0.066 | +0.025 to +0.104 | 0.000 |
| tfidf+pool+swepool [ens] | +0.054 | +0.013 to +0.094 | 0.005 |
| tfidf+pool+swepool+pst [ens] | +0.069 | +0.026 to +0.109 | 0.002 |
| tfidf+pst [ens] | +0.068 | +0.025 to +0.112 | 0.001 |
| tfidf+synth [ens] | +0.044 | -0.003 to +0.093 | 0.033 |
| unixcoder+pool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [ens] | -0.005 | -0.034 to +0.022 | 0.664 |
| unixcoder+pool+pw+es+soft+freeze+ht+tag+pst [ens] | -0.004 | -0.035 to +0.027 | 0.613 |
| unixcoder+pool+swepool+pw+es+soft+freeze+ht+tag+pst & tfidf+pool+pst [ens] | -0.006 | -0.036 to +0.026 | 0.658 |
| unixcoder+pool+swepool+pw+es+soft+freeze+ht+tag+pst [ens] | -0.042 | -0.076 to -0.008 | 0.989 |
