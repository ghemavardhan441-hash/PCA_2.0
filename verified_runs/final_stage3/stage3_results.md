# Stage 3 results: cascade pruning and clarification questions

Requirement instances: 464. Detected 963 → repository evidence 505 → unresolved 458 → after cascade pruning 429 (−29, 6.3%) → asked (k = 3) 419.
Requirement instances with at least one question: 220 of 464; mean questions per requirement 0.90.

| Ambiguity type | Unresolved | Pruned by cascade | Asked |
|---|---|---|---|
| Functional | 180 | 12 | 168 |
| Parametric | 22 | 0 | 22 |
| Dependency | 52 | 0 | 42 |
| Contextual | 204 | 17 | 187 |

## BERTScore vs reference questions (n = 259 questions with a reference)

| Ambiguity type | n | Precision | Recall | F1 |
|---|---|---|---|---|
| Functional | 95 | 0.886 | 0.877 | 0.881 |
| Parametric | 14 | 0.877 | 0.882 | 0.879 |
| Dependency | 27 | 0.880 | 0.867 | 0.874 |
| Contextual | 123 | 0.881 | 0.872 | 0.876 |
| **All** | 259 | 0.883 | 0.874 | 0.878 |
