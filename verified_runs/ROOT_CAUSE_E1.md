# Why Standard RAG and RepoCoder beat PCA in E1 — root cause, fix, and framing for the TA

All numbers: CoderEval-Python, 128 eligible tasks (reference passes), GPT-4.1-mini and GPT-4.1 pooled, 3 runs each.
Analysis is offline (no API calls): `experiments/diag/rootcause_e1.py` → `outputs/diag/rootcause_e1.csv`.

## 1. Where the gap comes from

PCA decides per task what to show. Splitting the tasks by what PCA actually added:

| PCA added | Tasks | Direct | PCA | ClarifyGPT | Standard RAG | RepoCoder |
|---|---|---|---|---|---|---|
| nothing (no ambiguity detected) | 14 | 58.3 | 57.1 | 64.3 | 63.1 | 69.0 |
| **questions and answers only, no code** | **46** | 9.4 | 13.0 | 11.2 | **21.7** | **26.4** |
| repository code only | 59 | 5.4 | 10.7 | 10.5 | 9.9 | 12.4 |
| both | 9 | 0.0 | 0.0 | 3.7 | 0.0 | 3.7 |
| **all** | 128 | 12.2 | 15.9 | 16.1 | 19.3 | 23.0 |

* Of RAG's +3.4 pp lead over PCA, **+3.1 pp comes from the 46 tasks where PCA showed no code**.
* Of RepoCoder's +7.2 pp lead, +4.8 pp comes from those same 46 tasks; the rest is RepoCoder's second, draft-based retrieval.
* Where PCA did show code (59 tasks), PCA and RAG are equal (10.7 vs 9.9).

## 2. Root cause: PCA's retrieval query hides the code the model needs

**Cause 1 — the type keywords in the Stage 2 query.** PCA retrieves with `docstring + a fixed keyword list per ambiguity type`
(e.g. "parameter type format range input argument definition data type…"). These generic words pull the query embedding away
from the function's topic. Top-1 chunk, same masked index:

| Query | Mean similarity | Passes θ = 0.45 | From a test file | From the target's own file | Holds the reference's helpers |
|---|---|---|---|---|---|
| name + docstring (RAG) | **0.584** | **86%** | 17% | **48%** | **23%** |
| docstring + Functional keywords | 0.470 | 55% | 30% | 36% | 18% |
| docstring + Parametric keywords | 0.490 | 60% | 17% | 34% | 20% |
| docstring + Dependency keywords | 0.503 | 62% | 20% | 39% | 18% |
| docstring + Contextual keywords | 0.467 | 51% | 13% | 32% | 19% |

On the 46 "questions only" tasks, the typed queries pass θ in 0–10% of cases; the plain query passes in 70%.

**Cause 2 — the θ gate turns "not found" into "show nothing".** When the typed query scores below θ, PCA treats the ambiguity
as unresolved and only asks a question. The code that a plain query finds for those tasks is withheld.

**Cause 3 — the answers carry few concrete names.** The simulated developer answers in prose. Measured over tasks whose
reference uses repository helpers ("dependencies": names the reference calls that are defined in the repository):

| What the generator sees | Share of the reference's repository dependencies present |
|---|---|
| Docstring alone | 10% |
| PCA answers | 7% |
| PCA code snippets | 12% |
| **PCA, everything** | **19%** |
| ClarifyGPT answers | 20% |
| Standard RAG snippets | 43% |
| RepoCoder snippets | 46% |

On the 21 tasks where RepoCoder beats PCA, RepoCoder's prompt holds 64% of the needed helpers, PCA's 21%.

**What is NOT the cause.**
* Not the questions themselves: on the 46 tasks, PCA's Q&A raises Direct from 9.4 to 13.0, a little above ClarifyGPT (11.2).
* Not test-file leakage: RAG and RepoCoder gain as much on tasks with no test-file snippet.
* Not verbatim copying: near-copies are 3–4 of the retrieval baselines' 25–32 passes.

**One fairness caveat for the retrieval baselines.** On 35 of the 128 tasks, the retrieved snippets share at least one
line of code with the hidden reference (sibling functions such as sync/async twins or a `validate_from_dict` next to
`validate_from_content`; the target itself is masked). The retrieval lead is concentrated there:

| Tasks | Direct | PCA | RAG | RepoCoder |
|---|---|---|---|---|
| snippets share no line with the reference (93) | 13.3 | 17.2 | 18.5 (+1.3) | 22.0 (+4.8) |
| snippets share a line with the reference (35) | 9.5 | 12.4 | 21.4 (+9.0) | 25.7 (+13.3) |

This is legitimate repository reuse, but the paper should report both rows.

## 3. The fix (built, checked offline, not yet run: API quota exhausted)

Keep PCA's detector, questions and answers unchanged, and fix only how evidence is retrieved and shown:

* **`pcafix`** = plain "name + docstring" retrieval, top-3 masked snippets, always shown (no type keywords, no θ gate on showing
  code; θ is still used by the cascade to decide which ambiguities need a question) + the unchanged PCA clarifications.
* **`pcafix_rc`** = RepoCoder's draft-based iteration-2 snippets + the unchanged PCA clarifications.

Offline checks on the built prompts (`outputs/e1/dryrun_prompts_*.json`):

| Variant | Holds the reference's helpers | Prompts with ≥ 3 reference lines in the snippets |
|---|---|---|
| PCA (submitted) | 19% | 1 of 152 |
| pcafix | **48%** | 6 of 456 (same exposure as Standard RAG) |
| pcafix_rc | **47–50%** | 3–5 of 456 (same exposure as RepoCoder) |

They reuse PCA's existing questions and answers, so they need one generation per task and run:
1,824 GPT calls in total (152 tasks × 3 runs × 2 generators × 2 variants). Command, once quota is back:

```
python -I experiments/e1/run_e1.py --benchmark path/to/CoderEval4Python.json --index PCA_1.0/results/stage2 --gens gpt41mini,gpt41 --methods pcafix,pcafix_rc
python -I experiments/stage5_6/run_harness.py --dir outputs/e1/harness --only-missing
```

**Pre-registered reading (written before any result):** `pcafix` is compared with Standard RAG and `pcafix_rc` with RepoCoder.
The only difference in each pair is PCA's questions and answers, so each comparison isolates what clarification adds on top
of retrieval. Report the paired 95% CI per generator, the dev / test repository split, and the overlap / no-overlap split above.
Because this diagnosis used all 152 tasks, the test-split result is the one to quote as confirmatory.

## 4. Honest framing for the TA

**Claims that still hold**

| Claim | Evidence | What the paper should say |
|---|---|---|
| PCA improves on direct generation | +5.2 pp on GPT-4.1-mini (95% CI +0.8 to +10.2); +5.4 pp on eligible tasks across the original three models | "PCA improves Pass@1 over direct generation on CoderEval." |
| The gain shrinks with a stronger generator | +2.1 pp on GPT-4.1, CI −1.8 to +6.0 | "With GPT-4.1 the gain is smaller and not significant." Report it; this is the E2 result. |
| PCA's targeted clarification is as good as ClarifyGPT's | 15.9 vs 16.1 on both models; CI of the difference spans zero | "PCA matches ClarifyGPT while asking only when the detector flags a type." |
| Real developer answers would help much more | Oracle answers: +9.9 pp over direct on eligible tasks | "The value of clarification is bounded by the answerer; with intent-aware answers PCA reaches +9.9 pp." |
| The detector is sound | 0.716 macro-F1, 0.739 on CoderEval, against human-validated labels | Unchanged. |

**Claims that no longer hold**

| Old claim | Why not | What to write instead |
|---|---|---|
| PCA beats repository-aware baselines | Standard RAG +3.4 pp and RepoCoder +7.2 pp ahead of PCA | "Retrieval-first baselines outperform PCA's current evidence step; the gap comes from PCA withholding code on 46 tasks (Section 2)." |
| PCA's ambiguity-typed retrieval finds better evidence | Typed queries find fewer of the needed helpers (12–20%) than a plain query (23% top-1, 43% top-3) | Drop the claim; present type-driven retrieval as a negative finding. |
| The gain holds for every model | Not significant on GPT-4.1; Gemini not run (credits ran out) | Report two generators only (the plan's budget option). |

**Recommended framing:** PCA's contribution is *when and what to ask*, not *what to retrieve*. Its detector and question
policy match ClarifyGPT and add value over direct generation, while its evidence step is weaker than plain retrieval. If
`pcafix` / `pcafix_rc` beat RAG / RepoCoder once run, the paper's claim becomes "clarification adds value on top of
retrieval", which is stronger and easier to defend than the old one. If they do not, the honest claim is the narrower one
above.

## 5. Result of the fix (GPT-4.1-mini, run 1 only, 304 calls, run 2026-12-25)

Only GPT-4.1-mini, one run, to save credit. Compared with the baselines' run 1 (paired) and their 3-run means.

| Pass@1 % (128 eligible tasks) | Run 1 | 3-run mean |
|---|---|---|
| Direct | 9.38 | 10.68 |
| PCA (submitted) | 16.41 | 15.89 |
| ClarifyGPT | 17.19 | 16.15 |
| Standard RAG | 17.19 | 17.71 |
| **pcafix** (RAG snippets + PCA Q&A) | **17.97** | — |
| RepoCoder | 22.66 | 22.14 |
| **pcafix_rc** (RepoCoder snippets + PCA Q&A) | **21.88** | — |

| Paired comparison, run 1 | Difference | 95% CI | Fixed / broken | McNemar p |
|---|---|---|---|---|
| pcafix − Standard RAG | +0.78 pp | −3.91 to +5.47 | 5 / 4 | 1.00 |
| pcafix_rc − RepoCoder | −0.78 pp | −4.69 to +3.12 | 3 / 4 | 1.00 |
| pcafix_rc − PCA (submitted) | **+5.47 pp** | +1.56 to +10.16 | 8 / 1 | 0.039 |
| pcafix_rc − Direct | **+12.50 pp** | +7.03 to +18.75 | 17 / 1 | < 0.001 |

* The fix closes the gap: fixed PCA ties Standard RAG and RepoCoder, and the RepoCoder-based version beats the submitted PCA
  by +5.5 pp (significant).
* PCA's simulated questions and answers add nothing measurable on top of retrieval: on the 46 tasks where PCA has Q&A,
  pcafix equals RAG (17.4 vs 17.4) and pcafix_rc equals RepoCoder (21.7 vs 21.7).
* Test split (25 repositories): all retrieval methods 10.9–12.5, PCA 12.5, Direct 9.4; dev split: larger spread.
* Single run, one generator: treat as indicative; differences of about ±1 pp are within run-to-run noise.

## 6. The answering stage is the main bottleneck (offline analysis)

**How questions are asked (Stage 3).** Only for ambiguity types that Stage 2 could NOT resolve from the repository (the
typed search scored below θ), after the cascade, at most 3 per requirement. The question generator (gpt-4.1-mini, T = 0.3)
sees only the requirement and the ambiguity type, never the repository.

**How answers are made (Stage 4).** The "developer" is gpt-4.1-mini (T = 0.3, 300 tokens). It sees the requirement, the
question and the top-3 masked repository chunks (500 characters each) retrieved for "docstring + question". It is told to
"answer precisely from your intent and the repository code shown" and "Do not say I don't know", but it has no intent: it
only knows what the chunks show (138 of 419 contexts include a project test file), so it paraphrases them or guesses.

**The contradiction.** PCA asks the developer exactly where the repository search failed, but the simulated developer only
knows the repository. Its answers cannot add the "missing context" that is PCA's premise.

**Evidence: same questions, better answers** (GPT-4.1-mini, run 1, 128 eligible tasks; "oracle" = PCA's own questions and
context, answers written by a model that saw the reference solution; 1 of 419 oracle answers contains a reference code line):

| Pass@1 % | Direct | PCA | Oracle answers | Standard RAG | RepoCoder |
|---|---|---|---|---|---|
| 46 tasks with questions only | 4.3 | 13.0 | **30.4** | 17.4 | 21.7 |
| All 128 tasks | 9.4 | 16.4 | **24.2** | 17.2 | 22.7 |

Oracle vs RAG: 13 / 4 discordant, p = 0.049; vs RepoCoder 12 / 10, p = 0.83; vs PCA 12 / 2, p = 0.013. This is with PCA's
original weak retrieval.

**How published work simulates the user.** ClarifyGPT (Mu et al., FSE 2024) gives its simulated user the requirement and the
ground-truth test cases, not the reference code. A simulated developer that knows the intent is the accepted protocol; ours
knew nothing beyond the repository.

**Proposed fix (not run).** An informed simulated developer: requirement + question + masked snippets + CoderEval's own
`oracle_context` field (names of the project APIs, classes and variables the intended implementation uses; it lists 80% of
the reference's repository dependencies) + the human-written `human_label`; answers in prose, no code, "not known" allowed.
ClarifyGPT gets the identical answerer (TA plan: same answer source). Combined with the `pcafix` retrieval. GPT-4.1-mini,
one run: about 1,100 calls, roughly $0.30.

## 7. Result of the answering fix (informed simulated developer; GPT-4.1-mini, run 1, run 2026-12-25)

Script: `experiments/e1/informed_dev.py` (answers: `outputs/e1/informed_answers.json`). The developer sees the docstring,
CoderEval's `human_label` and the NAMES in `oracle_context`; never the reference code or tests; prose only. It answered
PCA's 131 questions (69 tasks) and ClarifyGPT's 378 questions (126 tasks). Leak check: 0 answers contain two or more
reference code lines; the 4 single-line hits are a constant name listed in `oracle_context`.
Cost: 965 calls (509 answers + 456 generations), $0.35.

| Pass@1 % (128 eligible tasks) | Run 1 | 3-run mean |
|---|---|---|
| Direct | 9.38 | 10.68 |
| PCA (submitted) | 16.41 | 15.89 |
| ClarifyGPT (original answers) | 17.19 | 16.15 |
| ClarifyGPT (informed developer) | 14.84 | — |
| Standard RAG | 17.19 | 17.71 |
| RepoCoder | 22.66 | 22.14 |
| **PCA, fixed retrieval + informed developer (`pcainf`)** | **21.88** | — |
| PCA, RepoCoder retrieval + informed developer (`pcainf_rc`) | 21.88 | — |
| Oracle answers (upper bound) | 24.22 | — |

| Paired comparison | Difference | 95% CI | Wins / losses | McNemar p |
|---|---|---|---|---|
| pcainf − Standard RAG (3-run mean) | **+4.17 pp** | +0.78 to +8.07 | 8 / 2 (run 1) | 0.109 |
| pcainf − RepoCoder (3-run mean) | −0.26 pp | −5.47 to +4.95 | 5 / 6 (run 1) | 1.00 |
| pcainf − ClarifyGPT, same informed developer | **+7.03 pp** | +0.78 to +14.06 | 14 / 5 | 0.064 |
| pcainf − PCA (submitted) | +5.47 pp | 0.00 to +10.94 | 10 / 3 | 0.092 |
| pcainf − Direct | **+12.50 pp** | +6.25 to +18.75 | 18 / 2 | < 0.001 |

* With an informed developer, PCA's clarification adds value on top of retrieval: on the 46 tasks where PCA asks questions,
  pcainf 26.1 vs RAG 17.4 and pcafix (same snippets, old answers) 17.4; RepoCoder 21.7; oracle 30.4.
* PCA beats Standard RAG (CI excludes 0 against RAG's 3-run mean) and ties RepoCoder.
* PCA beats ClarifyGPT when both get the same developer: ClarifyGPT's questions target implementation differences between
  sampled programs and it has no repository evidence, so the informed answers did not help it (14.8 vs 17.2).
* Test split (25 held-out repositories, confirmatory for the fix): pcainf 17.2; Direct 9.4; PCA, RAG, RepoCoder and
  ClarifyGPT all 12.5. Dev split: RepoCoder 32.8, pcainf_rc 29.7, pcainf 26.6, RAG 21.9.
* Single run on one generator: indicative. Confirming needs runs 2-3 (about $0.45 for pcainf + clarifygptinf) and GPT-4.1.

## 8. Confirmation: 3 runs (GPT-4.1-mini, runs 2-3 added 2026-12-25, 608 calls)

Same informed answers; code generation repeated (T = 0.2), as for the other methods.

| Pass@1 % (128 eligible tasks) | Mean ± SD over 3 runs | Runs |
|---|---|---|
| Direct | 10.68 ± 1.19 | 9.38 / 11.72 / 10.94 |
| PCA (submitted) | 15.89 ± 0.90 | 16.41 / 16.41 / 14.84 |
| ClarifyGPT (original answers) | 16.15 ± 1.19 | 17.19 / 14.84 / 16.41 |
| ClarifyGPT (informed developer) | 14.32 ± 0.90 | 14.84 / 14.84 / 13.28 |
| Standard RAG | 17.71 ± 0.90 | 17.19 / 17.19 / 18.75 |
| RepoCoder | 22.14 ± 0.90 | 22.66 / 22.66 / 21.09 |
| **PCA, fixed (pcainf)** | **22.14 ± 0.45** | 21.88 / 21.88 / 22.66 |

| PCA fixed minus … (task-level 3-run means) | Difference | 95% CI | Majority-of-3 wins/losses | McNemar p |
|---|---|---|---|---|
| Standard RAG | **+4.43 pp** | +1.04 to +8.33 | 7 / 0 | **0.016** |
| RepoCoder | 0.00 pp | −5.21 to +5.21 | 6 / 7 | 1.00 |
| ClarifyGPT, same informed developer | **+7.81 pp** | +1.30 to +14.58 | 15 / 6 | 0.078 |
| ClarifyGPT, original answers | +5.99 pp | −0.26 to +12.50 | 13 / 6 | 0.167 |
| PCA (submitted) | **+6.25 pp** | +1.04 to +11.98 | 11 / 3 | 0.057 |
| Direct | **+11.46 pp** | +5.47 to +17.97 | 17 / 3 | **0.003** |

Test split (25 held-out repositories, 64 tasks; confirmatory): PCA fixed 17.2; RAG 12.0; RepoCoder 12.5; ClarifyGPT 12.5-13.0;
Direct 9.4. PCA fixed − RAG +5.21 [+0.52, +11.46]; − RepoCoder +4.69 [0.00, +10.94].
Dev split: RepoCoder 31.8, PCA fixed 27.1, RAG 23.4.

Confirmed on GPT-4.1-mini: fixed PCA beats Standard RAG, beats ClarifyGPT under the same answer source, beats the submitted
PCA, and ties RepoCoder overall (ahead on the held-out repositories, behind on the dev repositories). Not yet run on GPT-4.1.

## 9. Fixed PCA on GPT-4.1 (E2 stronger generator; 3 runs, 906 calls, $2.62, 2026-12-25)

| Pass@1 % (128 eligible tasks) | Mean ± SD over 3 runs |
|---|---|
| Direct | 13.80 ± 0.45 |
| PCA (submitted) | 15.89 ± 0.45 |
| ClarifyGPT (original answers) | 16.15 ± 0.45 |
| ClarifyGPT (informed developer) | 15.89 ± 0.45 |
| Standard RAG | 20.83 ± 0.90 |
| RepoCoder | 23.96 ± 0.45 |
| **PCA, fixed** | **23.70 ± 1.19** |

| PCA fixed minus … | Difference | 95% CI | Majority-of-3 W/L | McNemar p |
|---|---|---|---|---|
| Direct | **+9.90 pp** | +4.17 to +16.15 | 16 / 2 | **0.001** |
| PCA (submitted) | **+7.81 pp** | +2.34 to +13.80 | 14 / 2 | **0.004** |
| ClarifyGPT (original) | **+7.55 pp** | +2.08 to +13.80 | 14 / 4 | **0.031** |
| ClarifyGPT (same informed developer) | **+7.81 pp** | +1.30 to +14.58 | 16 / 5 | **0.027** |
| Standard RAG | +2.86 pp | −1.04 to +7.29 | 7 / 2 | 0.180 |
| RepoCoder | −0.26 pp | −4.95 to +4.43 | 6 / 5 | 1.00 |

Tasks with questions (46): PCA fixed 31.9, RepoCoder 29.7, RAG 26.1. Test split: PCA fixed 19.3, RepoCoder 16.1, RAG 15.1.
E2 (gain over Direct): GPT-4.1-mini +11.46 pp, GPT-4.1 +9.90 pp; both significant.

## 10. Fixed PCA on the DeepSeek track (DeepSeek V4.1 Flash via Sarvam; 3 runs, 453 free calls, 2026-12-25)

Same pipeline: Stages 1-3 unchanged (DeepSeek track's own 135 questions on 72 tasks), informed answers by GPT-4.1-mini
(135 answers, 0 with reference code), fixed retrieval, generation T = 0.2, 800 tokens. Direct and submitted PCA reuse the
main experiment's three runs. 127 eligible tasks.

| Pass@1 % | Mean ± SD over 3 runs |
|---|---|
| Direct | 13.12 ± 0.91 |
| PCA (submitted) | 16.54 ± 2.08 |
| **PCA, fixed** | **24.15 ± 0.91** |

| Comparison | Difference | 95% CI | Majority-of-3 W/L | McNemar p |
|---|---|---|---|---|
| PCA fixed − Direct | **+11.02 pp** | +4.46 to +17.59 | 17 / 3 | **0.003** |
| PCA fixed − PCA (submitted) | **+7.61 pp** | +1.84 to +13.39 | 14 / 3 | **0.013** |
| PCA (submitted) − Direct | +3.41 pp | −1.84 to +8.66 | 8 / 5 | 0.581 |

Tasks with questions (58): Direct 16.1, PCA 14.9, PCA fixed 25.3. Test split: Direct 9.9, PCA 11.5, PCA fixed 20.3.
The Gemini track (Gemini 3.5 Flash-Lite) was not rerun: Gemini prepaid credits are depleted.

## 11. Gemini track (fixed PCA, 3 runs)

Model: gemini-3.5-flash-lite (the model the API served for the original Gemini track). 480 code-generation calls on a
free-tier key, throttled (one worker, 4.5 s apart), 0 failures. Baseline and submitted-PCA runs are reused from the
main experiment; informed answers: 153 questions on 79 tasks, 0 containing reference code.

136 eligible tasks (of 160), 3 runs each:

| Method | Pass@1 (%) | Runs |
|---|---|---|
| Baseline | 14.71 ± 0.74 | 14.71 / 13.97 / 15.44 |
| Submitted PCA (old design) | 22.06 ± 0.74 | 22.79 / 22.06 / 21.32 |
| **PCA (fixed)** | **26.23 ± 0.85** | 27.21 / 25.74 / 25.74 |

* PCA − Baseline: +11.52 pp [+5.64, +17.65], 21 fixed / 3 broken, McNemar p < 0.001.
* PCA − submitted PCA: +4.17 pp [−1.72, +10.29], 13/6, p = 0.167.
* Submitted PCA − Baseline: +7.35 pp [+2.94, +12.25], 11/0, p = 0.001.
* 65 tasks with questions: Baseline 16.4, submitted PCA 25.6, PCA 33.3.
* Test split (70 tasks): 11.4 / 15.7 / 23.3. Dev split (66 tasks): 18.2 / 28.8 / 29.3.

The gain over the baseline is the same size on all four generators (+9.9 to +11.5 pp).
Scored with `python -I experiments/e1/compare_track.py gem35lite gemini`.
