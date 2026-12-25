# Stage 1 outputs for Stages 2-6 (leak-free, out-of-fold)

Detector: `unixcoder+pool+swepool+pw+es+soft+freeze+ht+tag+pst`, seed ensemble, out-of-fold predictions from grouped 5-fold CV; thresholds tuned on validation folds only.

- CoderEval rows in annotations_LABELED.xlsx: 464 (per generator: {'gemini': 161, 'gpt': 152, 'deepseek': 151}), 179 functions, 192 distinct prompts; every row has an out-of-fold prediction.
- CoderEval4Python.json has 230 functions; 51 of them have no annotated prompt and are not covered (the submitted Stages 5-6 skip them too).

| Over the CoderEval rows | Functional | Parametric | Dependency | Contextual |
|---|---|---|---|---|
| detected (share of rows) | 0.66 | 0.16 | 0.44 | 0.81 |
| oracle v3.2 label (share) | 0.50 | 0.19 | 0.34 | 0.70 |
| detector recall vs oracle | 0.85 | 0.52 | 0.85 | 0.92 |
| detector precision vs oracle | 0.65 | 0.62 | 0.65 | 0.80 |
| F1 vs oracle | 0.74 | 0.57 | 0.74 | 0.86 |

Rows with no detected type: 7.8% (oracle: 13.8%).
Mean types per row: detector 2.08, oracle 1.73.
