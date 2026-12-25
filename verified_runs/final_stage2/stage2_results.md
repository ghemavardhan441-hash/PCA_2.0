# Stage 2 results (repository context localization and resolution)

Population: 464 CoderEval requirement instances (428 with at least one detected ambiguity; 165 tasks), 963 detected ambiguity instances.
Target function masked from the repository index for its own task; injected snippets revealing the target: 0.
Without masking, the top-ranked chunk would have been the target function itself for 415 of 912 indexed instances (45.5%).
Instances whose repository is not in the index: 51 (counted as unresolved).

## Table 6. Repository-based ambiguity resolution across ambiguity types

| Ambiguity type | Detected | Repository-supported (%) | Unresolved (%) | Median similarity |
|---|---|---|---|---|
| Functional | 307 | 41.4 | 58.6 | 0.408 |
| Parametric | 73 | 69.9 | 30.1 | 0.504 |
| Dependency | 206 | 74.8 | 25.2 | 0.577 |
| Contextual | 377 | 45.9 | 54.1 | 0.444 |
| **All** | **963** | **52.4** (505) | **47.6** (458) | 0.467 |

## Threshold sensitivity (share repository-supported)

| θ | Functional | Parametric | Dependency | Contextual | All | All, if the target were NOT masked |
|---|---|---|---|---|---|---|
| 0.30 | 83.1 | 94.5 | 92.2 | 85.7 | 86.9 | 87.5 |
| 0.35 | 66.4 | 87.7 | 87.9 | 74.8 | 75.9 | 76.6 |
| 0.40 | 48.5 | 82.2 | 81.6 | 58.1 | 61.9 | 66.5 |
| 0.45 | 41.4 | 69.9 | 74.8 | 45.9 | 52.4 | 59.6 |
| 0.50 | 25.4 | 53.4 | 61.7 | 35.0 | 39.0 | 49.7 |
| 0.55 | 17.9 | 37.0 | 53.9 | 26.0 | 30.2 | 45.3 |
| 0.60 | 10.4 | 21.9 | 38.8 | 16.7 | 19.8 | 34.2 |
| 0.65 | 6.2 | 16.4 | 26.2 | 11.7 | 13.4 | 26.0 |
| 0.70 | 2.0 | 4.1 | 11.2 | 6.6 | 5.9 | 19.4 |

Rows per requirement: {0: 225, 1: 58, 2: 120, 3: 37, 4: 24} repository-supported types per requirement instance.

Human relevance sheet: 50 repository-supported snippets, stratified by type ({'Dependency': 13, 'Functional': 13, 'Contextual': 12, 'Parametric': 12}), similarity hidden.
