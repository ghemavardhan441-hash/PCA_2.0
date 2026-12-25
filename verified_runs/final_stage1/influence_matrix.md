# Influence matrix I(t → t′) rebuilt from the v3.2 labels

Formula unchanged from the submitted pipeline: I(i→j) = max(0, P(j|i) − P(j|¬i)); diagonal 0; the normalised version (divided by its maximum) is what Stage 2's cascade uses.

**main: CoderEval pool (training-only) — n = 1090, positive rate F/P/D/C = 0.42/0.12/0.39/0.77**

| resolved ↓ / influenced → | Functional | Parametric | Dependency | Contextual |
|---|---|---|---|---|
| Functional | 0.000 | 0.120 | 0.000 | 0.115 |
| Parametric | 0.286 | 0.000 | 0.000 | 0.000 |
| Dependency | 0.000 | 0.000 | 0.000 | 0.340 |
| Contextual | 0.160 | 0.000 | 0.458 | 0.000 |

**alt: CoderEval pool + SWE-bench pool — n = 1814, positive rate F/P/D/C = 0.32/0.07/0.27/0.84**

| resolved ↓ / influenced → | Functional | Parametric | Dependency | Contextual |
|---|---|---|---|---|
| Functional | 0.000 | 0.111 | 0.012 | 0.053 |
| Parametric | 0.369 | 0.000 | 0.101 | 0.000 |
| Dependency | 0.014 | 0.034 | 0.000 | 0.199 |
| Contextual | 0.085 | 0.000 | 0.290 | 0.000 |

**check: 192 CoderEval evaluation prompts (not leak-free) — n = 192, positive rate F/P/D/C = 0.48/0.18/0.35/0.70**

| resolved ↓ / influenced → | Functional | Parametric | Dependency | Contextual |
|---|---|---|---|---|
| Functional | 0.000 | 0.109 | 0.000 | 0.000 |
| Parametric | 0.183 | 0.000 | 0.000 | 0.153 |
| Dependency | 0.000 | 0.000 | 0.000 | 0.456 |
| Contextual | 0.000 | 0.110 | 0.496 | 0.000 |

**old matrix (submitted, old labels)**

| resolved ↓ / influenced → | Functional | Parametric | Dependency | Contextual |
|---|---|---|---|---|
| Functional | 0.000 | 0.254 | 0.102 | 0.204 |
| Parametric | 0.224 | 0.000 | 0.082 | 0.063 |
| Dependency | 0.104 | 0.094 | 0.000 | 0.346 |
| Contextual | 0.179 | 0.063 | 0.299 | 0.000 |

**main, normalised (the one Stage 2 loads)**

| resolved ↓ / influenced → | Functional | Parametric | Dependency | Contextual |
|---|---|---|---|---|
| Functional | 0.000 | 0.261 | 0.000 | 0.252 |
| Parametric | 0.623 | 0.000 | 0.000 | 0.000 |
| Dependency | 0.000 | 0.000 | 0.000 | 0.741 |
| Contextual | 0.349 | 0.000 | 1.000 | 0.000 |

Mean absolute difference, main vs evaluation-prompt matrix: 0.050; vs CoderEval+SWE pool: 0.044.
