# PCA resubmission: numbers to use in the paper (all leak-free)

## Setup changes vs the submitted version
- Stage 1 detector: UniXcoder, grouped 5-fold CV by task, 3 seeds, out-of-fold predictions only. Macro-F1 0.716 (CoderEval 0.739).
- Target function masked from the repository index for its own task in Stage 2 and Stage 4 (the submitted run retrieved the target function itself for 45% of instances).
- Cascade pruning (Eq. 10-11) now actually applied (the submitted code skipped it).
- Oracle answers use the real CoderEval reference implementation (the submitted code passed the failed LLM output).
- Target models as actually served: GPT-4.1-mini (gpt-4.1-mini-2025-04-14); DeepSeek-V4.1-Flash via Sarvam (deepseekv4.1-flash-1214);
  Gemini: requested gemini-2.5-flash, the API served gemini-3.5-flash-lite for every call -> report Gemini-3.5-Flash-Lite.
- Evaluated tasks: 179 CoderEval tasks with an annotated requirement (463 model-task pairs), not 230.

## Stage 2 (Table 6)       verified_runs/final_stage2/stage2_results.md
963 detected ambiguities; repository evidence retrieved (sim >= 0.45) for 52.4% (Func 41.4, Param 69.9, Dep 74.8, Ctx 45.9).
Human check (50 snippets, 2 raters): judged useful 34% on average, kappa 0.34; 21% at sim 0.45-0.55 vs 43% at >= 0.55.

## Stage 3                   verified_runs/final_stage3/stage3_results.md
458 unresolved -> 429 after cascade pruning (-6.3%) -> 419 questions (k = 3) for 220 of 464 requirement instances.
BERTScore vs reference questions: P 0.883, R 0.874, F1 0.878 (per type 0.874-0.881).

## Stage 6 (Tables 8-9)     verified_runs/final_stage6/stage6_results.md, repeats.md
Headline (mean of 3 independent generation runs): pooled Pass@1 11.45 +- 0.37 -> 16.34 +- 1.02, +4.90 +- 1.39 pp;
pooled McNemar significant in every run (p = 5.3e-6, 1.2e-3, 5.1e-3).
Per model (3-run mean delta): DeepSeek +3.75 +- 2.68, GPT-4.1-mini +4.39 +- 1.37, Gemini +6.46 +- 1.30.
Run 1 (used for the ablation, same run for every condition): baseline 11.02 -> PCA 17.49 (+6.48, 37 fail->pass / 7 pass->fail).

## Ablation (run 1, pooled, n = 463)   Fig. 8
Baseline 11.02 | context only 14.25 (+3.24) | clarification only 13.17 (+2.16) | PCA without detector 15.12 (+4.10) |
PCA 17.49 (+6.48) | oracle answers 20.09 (+9.07, upper bound).
PCA vs no detector: 22 vs 11 discordant passes, p = 0.08, while asking 419 vs 722 questions (-42%) and injecting
505 vs 955 snippets (-47%): the detector keeps accuracy while sharply cutting interaction.
