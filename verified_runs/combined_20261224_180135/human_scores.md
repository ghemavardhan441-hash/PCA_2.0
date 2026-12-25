100 prompts with both humans ({'coderEval': 64, 'swe-bench': 36}); A=B agreement per type: [0.84, 0.91, 0.51, 0.89]
| Method (seed ens) | vs model-majority | vs human A | vs human B | vs A=B (agreed cells) | F1 F/P/D/C vs A=B |
|---|---|---|---|---|---|
| codebert+pool+pw+es+soft+freeze+ht+tag+pst | 0.671 | 0.585 | 0.660 | 0.669 | 0.70/0.58/0.52/0.87 |
| codebert+pool | 0.649 | 0.560 | 0.630 | 0.675 | 0.72/0.43/0.64/0.90 |
| codebert+pool+pw+es | 0.652 | 0.536 | 0.617 | 0.632 | 0.66/0.52/0.48/0.87 |
| codebert+synth | 0.610 | 0.562 | 0.617 | 0.660 | 0.66/0.50/0.61/0.87 |
| codebert | 0.604 | 0.532 | 0.619 | 0.606 | 0.68/0.43/0.43/0.88 |
| tfidf+pool | 0.613 | 0.502 | 0.583 | 0.577 | 0.59/0.43/0.40/0.88 |
| tfidf | 0.570 | 0.527 | 0.585 | 0.561 | 0.59/0.41/0.34/0.90 |
| predict every type | 0.522 | 0.506 | 0.611 | 0.508 | 0.62/0.25/0.27/0.89 |
| reference: human B as predictor | – | 0.686 | 1.000 | – | |
| reference: model-majority labels as predictor | 1.000 | 0.691 | 0.762 | 0.848 | |
