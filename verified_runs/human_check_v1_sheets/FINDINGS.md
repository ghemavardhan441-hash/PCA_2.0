# Human labels on the v1 audit sheets (100 prompts) - CORRECTED B file (2026-12-23)

The first B file sent was the wrong one; it is kept as SUPERSEDED_wrong_B_file_human_annotator_B_labeled.xlsx
and is not used. Correct files: human_A_v1_sheet_100.xlsx, human_B_v1_sheet_100.xlsx (from
Downloads/human_annotator_B.xlsx). Labelled with the v1 definitions; 100 prompts = calibration 50 + validation 50.

| Cohen kappa | Func | Param | Dep | Ctx | Mean |
|---|---|---|---|---|---|
| Human A vs human B (100) | 0.68 | 0.69 | 0.11 | 0.69 | 0.54 |
| same, CoderEval (64) | 0.69 | 0.69 | 0.18 | 0.78 | 0.59 |
| same, SWE-bench (36) | 0.66 | 0.64 | 0.03 | 0.25 | 0.40 |
| % identical A vs B | 84% | 91% | 51% | 89% | 79% |
| A / B vs v3.1 model majority (val 50) | 0.72 / 0.56 | 0.51 / 0.24 | 0.08 / 0.54 | 0.13 / 0.19 | |
| A / B vs v3 model majority (cal 50) | 0.54 / 0.69 | 0.65 / 0.76 | 0.41 / 0.46 | 0.15 / 0.19 | |
| A / B vs original released labels (100) | 0.41 / 0.39 | 0.25 / 0.26 | 0.21 / 0.18 | 0.30 / 0.32 | |

Positive rates A / B: Func 0.48/0.44, Param 0.21/0.14, Dep 0.09/0.56, Ctx 0.76/0.77.

Reading:
- Human-human agreement (mean 0.54) equals the agreement among the three strong models (0.54).
- Functional, Parametric, Contextual: humans agree substantially (~0.7).
- Contextual: both humans use the broad reading (~77% positive, SWE-bench 83-97%), unlike v3/v3.1.
- Dependency: the humans disagree (0.11). A marks only units that are not named (9%); B also marks
  named project units whose interface is not given (56%), which is the paper's Eq. 4 and the v3/v3.1
  reading (B vs v3.1 majority 0.54).
- Both humans agree poorly with the original released labels (~0.3): independent evidence for the root cause.
