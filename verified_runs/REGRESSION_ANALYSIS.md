# Why PCA breaks tasks the baseline solved (pass → fail)

Data: all 3 generation runs × 3 models, 463 model–task pairs per run.
Per-case list: `outputs/stage6/discordant_cases.csv`. Test errors re-run in Docker: `experiments/stage5_6/debug/regression_errors.txt`
(script `experiments/stage5_6/debug/explain_failures.py`).

## Size of the problem

| | DeepSeek | GPT-4.1-mini | Gemini | Total |
|---|---|---|---|---|
| Fail → pass (fixed by PCA), 3 runs | 32 | 26 | 35 | 93 events (39 distinct pairs) |
| Pass → fail (broken by PCA), 3 runs | 15 | 6 | 4 | 25 events (13 distinct pairs) |

- 8 of the 13 broken pairs break in two or more runs, so most of them are systematic, not luck. DeepSeek breaks 5 tasks in every run.
- **Noise floor:** the baseline alone disagrees with itself on 6–7 pairs between any two of its own runs, so about 3 of the 7–10 regressions per run are expected from sampling alone. On the 35 pairs where PCA added nothing to the prompt, there were 2 fixes and 1 break over 3 runs.
- Broken cases lean on clarification answers: 60% had Q&A and 36% had repository context. Fixed cases lean on repository context: 56% had context and 46% had Q&A.

## The three causes

| Cause | Pairs | Events | Cases (model) | What the test says |
|---|---|---|---|---|
| **A. The clarification answer invents repository details** | 5 | 12 (48%) | LRU `popitem` (DeepSeek), FIFO `popitem` (GPT), `values` (DeepSeek), `run_command` (DeepSeek), `cachedmethod` (Gemini) | Wrong result from private attributes that do not hold the data (`self.__order`, `self.__values`); `NameError: _cache`; `ModuleNotFoundError: makeprojects` |
| **B. Repository evidence misleads** | 5 | 9 (36%) | `validate_value` (DeepSeek, Gemini), `is_fill_request_seq` (GPT), `_explore_zipfile` (GPT), `update_last_applied_manifest_list_from_resp` (Gemini) | `'str' object has no attribute 'match'` (the snippet comes from a different version of the file than the test runs); `cannot import name 'ct'` (the snippet was shown without its import line); wrong output format (partial helper or a test-file snippet copied) |
| **C. Sampling noise** | 3 | 4 (16%) | RR `popitem` (DeepSeek, nothing added), `_legacy_mergeOrderings` (DeepSeek), `subclasses` (Gemini) | The added text is irrelevant or empty; the model just produced a different answer this time |

### A in detail
The simulated developer answers (Stage 4) are written by an LLM that confidently states repository facts it does not know. For example: "tracked using a `collections.OrderedDict` stored in the `__order` attribute", or "use the `_cache` helper", or "the standard method is `run_command` in `makeprojects/build_objects.py`". The code model trusts the answer over its own sensible default. The baseline used the public interface (`self.pop(key)`, `self[key]`) and passed.

### B in detail
- The repository index and the test harness use different snapshots of some repositories: in the test copy, `_label_value_pattern` is a string, not a compiled regex.
- Snippets are shown without the import lines that make their names resolve (`ct` is a module alias local to `split.py`).
- Some snippets come from test files, or show only part of a helper.

## What would fix it (to decide before any rerun)

| Fix | Targets | Kind of change |
|---|---|---|
| Ground every answer: it may only name identifiers that appear in the retrieved evidence or in the target file's symbol table; otherwise it must answer "not specified in the repository" | A | Stage 4 answer prompt + automatic identifier check |
| Generation prompt rule: use only names that appear in the docstring, signature or evidence; never introduce private (`__x`) attributes or helpers that were not shown | A, B | Stage 5 prompt |
| Show each snippet with its file's import lines; skip test files | B | Stage 2/5 evidence formatting |
| Build the repository index from the same repository snapshot the Docker harness tests against | B | Stage 2 re-index |
| Inject evidence only at higher similarity (the human check found 43% of snippets useful at sim ≥ 0.55 vs 21% at 0.45–0.55) | B | Stage 2 threshold |
| Keep reporting the 3-run mean | C | Nothing to fix |

**Expected effect, honestly:** removing every A and B break would add back about 7 tasks per run, roughly +1.5 pp, taking the gain from +4.9 to about +6.4 pp. Reaching the submitted +7.99 also needs more fixes (better answers: the oracle shows about 2.6 pp of headroom, and better retrieval for Functional and Contextual).

**Methodology caveat:** these fixes were found by looking at test failures. To stay defensible:
- Make them general rules, applied to every task.
- Freeze them before rerunning.
- Describe them in the paper as a design revision motivated by an error analysis.
- Best of all, check them on tasks that were not looked at here, for example a split by repository, or the HumanEval set.

**Note on the submitted paper's 38 / 1:** the baseline alone flips 6–7 pairs between its own runs, so only 1 pass → fail out of 463 pairs is unusually low. The submitted run's leak (the target function was retrieved for 45% of instances) probably explains it.
