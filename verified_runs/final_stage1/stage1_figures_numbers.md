# Stage 1 figures: numbers behind each figure

Requirements scored (Figs. 3-5, Table 5): 301 (192 CoderEval, 109 SWE-bench).

## Table 5. Performance of the multi-label ambiguity detector

| Ambiguity type | Positives | τ_t (CoderEval / SWE-bench) | Precision | Recall | F1 | ROC-AUC | AP |
|---|---|---|---|---|---|---|---|
| Functional | 121 | 0.36 / 0.37 | 0.59 | 0.82 | 0.69 | 0.782 | 0.716 |
| Parametric | 38 | 0.71 / 0.56 | 0.66 | 0.50 | 0.57 | 0.822 | 0.603 |
| Dependency | 79 | 0.56 / 0.44 | 0.62 | 0.81 | 0.70 | 0.897 | 0.780 |
| Contextual | 241 | 0.17 / 0.30 | 0.87 | 0.95 | 0.91 | 0.897 | 0.972 |
| Macro average | – | – | 0.68 | 0.77 | 0.716 | 0.850 | 0.768 |

τ_t is the mean validation-selected threshold (it is tuned per fold and per benchmark).

LaTeX:

```latex
\begin{tabular}{lcccccc}
\toprule
Ambiguity type & $\tau_t$ (CE / SWE) & Precision & Recall & F1 & ROC-AUC & AP \\
\midrule
Functional & 0.36 / 0.37 & 0.59 & 0.82 & 0.69 & 0.782 & 0.716 \\
Parametric & 0.71 / 0.56 & 0.66 & 0.50 & 0.57 & 0.822 & 0.603 \\
Dependency & 0.56 / 0.44 & 0.62 & 0.81 & 0.70 & 0.897 & 0.780 \\
Contextual & 0.17 / 0.30 & 0.87 & 0.95 & 0.91 & 0.897 & 0.972 \\
\midrule
Macro average & -- & 0.68 & 0.77 & 0.716 & 0.850 & 0.768 \\
\bottomrule
\end{tabular}
```

## Fig. 3  macro P/R/F1 = 0.684 / 0.771 / 0.716
Fig. 5 Functional: TN 111, FP 69, FN 22, TP 99
Fig. 5 Parametric: TN 253, FP 10, FN 19, TP 19
Fig. 5 Dependency: TN 182, FP 40, FN 15, TP 64
Fig. 5 Contextual: TN 27, FP 33, FN 11, TP 230

## Fig. 6 (n = 779 requirement instances: {'coderEval': 464, 'swe-bench': 315})
- detected ambiguity instances: 1470; requirements with none detected: 36
- types per requirement 0-4: [36, 216, 361, 132, 34]
- highest-priority type: {'Functional': 129, 'Parametric': 37, 'Dependency': 62, 'Contextual': 515}
- top-k (questions asked / removed by cascade / selected): k=1: 743 / 0 / 743; k=2: 927 / 343 / 1270; k=3: 1030 / 406 / 1436
- queue: detected 1470 -> top-3 1436 -> after cascade 1030; cascade removes 406 (28.3% of the top-3 queue); total reduction vs detected 29.9%
- sensitivity (alpha, asked, removed, selected, % removed): 0.3: 1014, 422, 1436, 29.4%; 0.4: 1020, 416, 1436, 29.0%; 0.5: 1025, 411, 1436, 28.6%; 0.6: 1030, 406, 1436, 28.3%; 0.7: 1040, 396, 1436, 27.6%; 0.8: 1056, 380, 1436, 26.5%; 0.9: 1075, 361, 1436, 25.1%

## Suggested captions

- **Figure 3.** Precision, recall, and F1-score of the PCA ambiguity detector for the four ambiguity types at the validation-selected thresholds (out-of-fold predictions on 301 requirements; grouped 5-fold cross-validation by task, three seeds).
- **Figure 4.** ROC (top) and precision–recall (bottom) curves of the PCA ambiguity detector per ambiguity type. Circles mark the operating point at the validation-selected thresholds; dashed lines show chance level (ROC) and the positive rate (precision–recall). Because thresholds are selected per fold and per benchmark, an operating point can lie slightly off the pooled curve.
- **Figure 5.** Confusion matrices of the PCA ambiguity detector per ambiguity type at the validation-selected thresholds (301 requirements).
- **Figure 6.** Priority-ranking and cascade analysis on 779 requirement instances: (a) number of ambiguity types detected per requirement; (b) highest-priority ambiguity type; (c) clarifications needed and candidates removed by cascade pruning for top-k selection; (d) clarification-queue reduction from detection through top-3 selection and cascade pruning; (e) sensitivity of cascade pruning to the ranking weight α (β = 1 − α); (f) directional influence I(t → t′) between ambiguity types, learned from training-only labels.
