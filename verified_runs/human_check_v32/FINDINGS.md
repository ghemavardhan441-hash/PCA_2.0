# Second human check: two new annotators with the frozen v3.2 rules (100 prompts)

## all (n = 100)

| | F | P | D | C | mean κ | macro-F1 |
|---|---|---|---|---|---|---|
| A vs B | 0.65 | 0.69 | 0.47 | 0.79 | 0.65 | 0.761 |
| A vs model majority | 0.75 | 0.81 | 0.73 | 0.79 | 0.77 | 0.853 |
| B vs model majority | 0.71 | 0.89 | 0.72 | 1.00 | 0.83 | 0.878 |
| positives A / B / majority | 28/28/37 | 13/9/11 | 19/40/29 | 75/82/82 | | |

## coderEval (n = 64)

| | F | P | D | C | mean κ | macro-F1 |
|---|---|---|---|---|---|---|
| A vs B | 0.54 | 0.72 | 0.45 | 0.75 | 0.61 | 0.744 |
| A vs model majority | 0.68 | 0.87 | 0.72 | 0.75 | 0.76 | 0.850 |
| B vs model majority | 0.69 | 0.84 | 0.69 | 1.00 | 0.80 | 0.869 |
| positives A / B / majority | 17/19/24 | 10/6/8 | 17/33/25 | 40/47/47 | | |

## swe-bench (n = 36)

| | F | P | D | C | mean κ | macro-F1 |
|---|---|---|---|---|---|---|
| A vs B | 0.86 | 0.64 | 0.39 | 1.00 | 0.72 | 0.753 |
| A vs model majority | 0.88 | 0.64 | 0.64 | 1.00 | 0.79 | 0.812 |
| B vs model majority | 0.74 | 1.00 | 0.68 | 1.00 | 0.86 | 0.886 |
| positives A / B / majority | 11/9/13 | 3/3/3 | 2/7/4 | 35/35/35 | | |

## Detector (seed ensemble) against the new humans

| Method | vs majority | vs A | vs B | vs A=B cells | SWE-bench vs A=B |
|---|---|---|---|---|---|
| codebert | 0.604 | 0.546 | 0.578 | 0.569 | 0.346 |
| codebert+pool | 0.649 | 0.601 | 0.615 | 0.639 | 0.439 |
| codebert+pool+pw+es | 0.652 | 0.598 | 0.601 | 0.630 | 0.342 |
| codebert+pool+pw+es+soft+freeze+ht+tag+pst | 0.671 | 0.603 | 0.613 | 0.620 | 0.380 |
| codebert+pw+es | 0.622 | 0.551 | 0.602 | 0.581 | 0.371 |
| codebert+synth | 0.610 | 0.552 | 0.601 | 0.590 | 0.418 |
| codebert+synth+pw+es | 0.626 | 0.577 | 0.609 | 0.619 | 0.435 |
| predict every type | 0.522 | 0.461 | 0.519 | 0.455 | 0.409 |
| source | 0.536 | 0.475 | 0.527 | 0.468 | 0.379 |
| tfidf | 0.570 | 0.512 | 0.556 | 0.521 | 0.304 |
| tfidf+pool | 0.613 | 0.562 | 0.578 | 0.591 | 0.330 |
| tfidf+pool+pst | 0.586 | 0.511 | 0.566 | 0.531 | 0.318 |
| tfidf+pst | 0.574 | 0.497 | 0.552 | 0.505 | 0.354 |
| tfidf+synth | 0.584 | 0.522 | 0.563 | 0.541 | 0.400 |
| unixcoder+pool+pw+es+soft+freeze+ht+tag+pst | 0.693 | 0.644 | 0.610 | 0.653 | 0.384 |
