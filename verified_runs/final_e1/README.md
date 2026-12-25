# End-to-end results (Stages 5-6, E1/E2): verified record

Scored outcomes behind the results document (Pass@1 on CoderEval-Python, CoderEval harness, temperature 0.2, 3 runs).

| File | Contents |
|---|---|
| `pass_outcomes.csv` | One row per task, run, method and generator: 1 if the generated solution passes the tests. |
| `reference_eligibility.csv` | Whether the reference solution passes the harness; results use only tasks where it does. |
| `informed_dev*.json`, `informed_answers.json` | Clarification questions and the simulated developer's answers (no reference code, no tests). |
| `results_numbers.json` | Every number in the end-to-end tables and figures (written by `experiments/results_doc/make_result_figures.py`). |

Method names: `direct` = Baseline (requirement only); `rag` = Standard RAG; `repocoder` = RepoCoder;
`clarifygpt` / `clarifygptinf` = ClarifyGPT with repository-only / intent-aware answers; `pca` = earlier PCA design;
`pcainf` = PCA; `pcafix`, `pcafix_rc`, `pcainf_rc` = run-1 ablations.
Generators: `gpt41mini` (GPT-4.1-mini), `gpt41` (GPT-4.1), `deepseek` (DeepSeek V4.1 Flash), `gem35lite` (Gemini 3.5 Flash-Lite).

The full generated code is not committed (22 MB); it is rebuilt by `experiments/e1/run_e1.py`.
