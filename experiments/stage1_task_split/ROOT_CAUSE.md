# Why the Stage 1 detector scores ~0.66 on unseen tasks

Date: 2026-12-23. Diagnostics run locally with `diagnose.py` (CPU), alongside the 3-seed
task-split run on Kaggle (`kaggle_task_split.ipynb`). All CV numbers use grouped 5-fold
cross-validation over all 798 benchmark rows, with every copy of a task in one fold, and are
scored against the original labels.

## The numbers

| What | Macro-F1 |
|---|---|
| Paper (released row-level split, test prompts seen in training) | 0.766 |
| Fine-tuned CodeBERT, task-level split, Kaggle 2×T4 (seeds 42/43/44) | 0.657 / 0.688 / 0.642 → **0.662 ± 0.024** |
| Same, Colab T4 (seeds 42/43; seed 44 lost) | 0.658 / 0.655 |
| **Label ceiling**: predict each copy of a prompt from its other copies | **0.788** |
| Predict every type present | 0.637 |
| **Source only**: knows just "CoderEval or SWE-bench" | **0.651** |
| TF-IDF + logistic regression (real prompts) | 0.635 |
| bge-small sentence embeddings + LR (real prompts) | 0.649 |
| Frozen CodeBERT + LR (real prompts) | 0.641 |

In the Kaggle run, Functional ROC-AUC is 0.52 ± 0.04 (chance level), and the tuned Parametric
threshold sits on the grid floor (0.15) for all three seeds, i.e. the model calls nearly every
prompt Parametric. Full outputs: `verified_runs/stage1_task_split_kaggle/`; the split is frozen
in `data/stage1_task_split.csv` (SHA-256 `2b22a54c…`).

Every model lands between 0.63 and 0.69, the same band as the trivial and source-only
baselines. The detector is mostly learning *which benchmark a prompt came from*.

## Root causes

1. **Labels depend on information the detector never sees (main cause).**
   The labeller (gpt-4o-mini, `stage1_ambiguity_detector.py`) was shown the prompt *plus one
   model's CoT steps, generated code and failure analysis*. The detector sees only the prompt.
   The same prompt appears up to 3 times (once per model's CoT data), and **181 of the 255
   repeated prompts have different labels across their copies** (pairwise copy agreement
   0.80–0.86 per type). Part of each label is about a model's failed attempt, not the prompt.
2. **Copies inflated the paper's score.** With a row-level split, 103 of 120 test prompts were
   in training, so the model could recall the label of a copy. That is why 0.766 sits close to
   the 0.788 ceiling, and why it drops to ~0.66 on unseen tasks.
3. **The synthetic training data is a different distribution.** 473 of the 530 synthetic
   prompts are Python code starting with `def`; real prompts are plain-English docstrings.
   Their labels are skewed (Dependency 65% vs 31% real; Contextual 22% vs 47%). Adding them
   lowered the embedding model (0.649 → 0.639, AUC 0.628 → 0.604) and frozen CodeBERT
   (0.641 → 0.632).
4. **Small, noisy test set.** 101 test rows (38 tasks) give a ±0.06 confidence interval, and
   the same seed moved 3 points between Colab and Kaggle (0.655 vs 0.688). One split with one
   seed cannot separate methods that differ by a few points.

## What to do (in order)

1. **Relabel prompt-only.** Show the labeller exactly what the detector sees (the prompt), with
   the same taxonomy, on the 302 unique prompts. Use 2–3 different LLMs at temperature 0 and
   take a majority vote, then have two people label a random 100 and report Cohen's kappa
   (the TA plan already asks for annotator and agreement records). Cost: about 900 API calls,
   well under $1 with mini/flash models.
2. **One row per task.** Train and evaluate on unique tasks, not on 798 rows with conflicting
   copies.
3. **Drop the current synthetic data,** or regenerate it in the real style (plain-English
   docstrings, real label balance) with the same prompt-only labelling, and keep it only if
   grouped CV improves.
4. **Then improve the model:** an LLM zero-/few-shot detector as a baseline (and possible main
   detector), and the fine-tuned encoder with early stopping on validation plus a 5-seed
   ensemble. Model changes on the current labels cannot get past the ~0.65 the source
   shortcut already gives.
5. **Evaluate with grouped 5-fold CV and several seeds,** always reported next to the
   predict-every-type and source-only baselines.

Caveat: a new detector changes which ambiguities Stage 1 hands to Stages 2–6 (the 1,655
detections). Whether to rerun the downstream stages with it is a decision for the TA.
