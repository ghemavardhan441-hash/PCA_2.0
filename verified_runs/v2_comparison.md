# PCA v2 vs submitted-design PCA (same baseline runs)

Held-out = tasks from the 25 repositories not involved in the regression analysis (excluded repositories: burgerbecky/makeprojects, neo4j/neo4j-python-driver, pexip/os-python-cachetools, pexip/os-zope, rak-n-rok/Krake, scieloorg/packtools, turicas/rows, ynikitenko/lena).

## all tasks

| Model | Baseline | PCA (submitted design) | PCA v2 | Δ v2 vs baseline | fixed / broken per run (old → v2) | McNemar p v2 per run |
|---|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash (n=151) | 11.04 ± 0.76 | 14.79 ± 2.13 | 12.14 ± 1.38 | +1.10 | 14/4 → 10/6; 8/6 → 8/10; 10/5 → 10/7 | 0.45, 0.81, 0.63 |
| GPT-4.1-mini (n=152) | 9.65 ± 1.00 | 14.04 ± 0.76 | 15.35 ± 0.38 | +5.70 | 10/1 → 11/1; 8/2 → 10/2; 8/3 → 10/2 | 0.0063, 0.039, 0.039 |
| Gemini-3.5-Flash-Lite (n=160) | 13.54 ± 0.95 | 20.00 ± 0.62 | 18.75 ± 1.08 | +5.21 | 13/2 → 14/5; 12/0 → 12/4; 10/2 → 13/5 | 0.064, 0.077, 0.096 |
| **Pooled** (n=463) | 11.45 ± 0.37 | 16.34 ± 1.02 | 15.48 ± 0.69 | +4.03 | 37/7 → 35/12; 28/8 → 30/16; 28/10 → 33/14 | 0.0011, 0.054, 0.0079 |

## held-out tasks

| Model | Baseline | PCA (submitted design) | PCA v2 | Δ v2 vs baseline | fixed / broken per run (old → v2) | McNemar p v2 per run |
|---|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash (n=86) | 7.36 ± 0.67 | 10.08 ± 1.34 | 11.63 ± 1.16 | +4.26 | 4/0 → 5/1; 1/0 → 4/2; 2/0 → 6/1 | 0.22, 0.69, 0.12 |
| GPT-4.1-mini (n=86) | 8.14 ± 0.00 | 10.47 ± 0.00 | 10.85 ± 0.67 | +2.71 | 2/0 → 2/0; 2/0 → 3/0; 2/0 → 2/0 | 0.5, 0.25, 0.5 |
| Gemini-3.5-Flash-Lite (n=92) | 10.51 ± 0.63 | 14.13 ± 0.00 | 15.94 ± 0.63 | +5.43 | 3/0 → 5/0; 4/0 → 5/0; 3/0 → 5/0 | 0.062, 0.062, 0.062 |
| **Pooled** (n=264) | 8.71 ± 0.00 | 11.62 ± 0.44 | 12.88 ± 0.38 | +4.17 | 9/0 → 12/1; 7/0 → 12/2; 7/0 → 13/1 | 0.0034, 0.013, 0.0018 |

## What the v2 fixes did (diagnosis)

Fixes tested (all applied to every task, frozen before the run): repository index rebuilt from the exact Docker snapshot,
source files only (test files 4 → 0 among the snippets of the 13 analysed tasks); snippets cut on whole lines and shown with
their file's import lines; developer answers allowed to say "not shown" and checked against the repository's symbol table
(first-pass answers naming something that does not exist: 58 of 419 → 1 of 410); generation rule "do not invent private
attributes or helper functions". Questions reused (364) or regenerated (46) with the unchanged generator.

Result: pooled Pass@1 15.48 ± 0.69 vs 16.34 ± 1.02 for the submitted design (difference within run-to-run noise); broken
tasks per run went up (7/8/10 → 12/16/14). By model: GPT-4.1-mini improves (14.04 → 15.35, p < 0.05 in all three runs,
broken stays 1–2), DeepSeek drops (14.79 → 12.14), Gemini is flat (20.00 → 18.75). On the held-out repositories v2 is
higher (11.62 → 12.88), but n = 264 and the differences are a few tasks.

Why: 23 of the 33 break events on the 13 analysed tasks still break. Looking at the code, most breaks are not invented
names but the model drifting away from what the docstring and its own default would give once anything is added:
e.g. `run_command` gets a different signature, `popitem` uses the real `__order` attribute but pops from it directly,
`subclasses` returns a list instead of a set after an answer about "runtime" subclasses. Three breaks happen with nothing
added at all, only the different prompt template. So the remaining regressions are driven by the generation model's
sensitivity to extra text, not by the evidence or answers being wrong, and grounding alone does not remove them.
