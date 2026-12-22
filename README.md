# PCA: Proactive Clarification Agent for Code Generation

Code, data and model for the manuscript *Proactive Clarification Agent (PCA)*, submitted to Information and Software Technology (INFSOF-D-26-02514).

PCA detects ambiguity in a programming requirement before code generation, resolves what it can from the repository, and asks targeted clarification questions for the rest. This repository is organised by pipeline stage.

| Stage | Folder | Paper | Status |
|---|---|---|---|
| 1. Ambiguity detection, prioritisation, cascade pruning | `stage1/` | §3.3, §5.1, §5.3; Tables 4–6; Figs. 3–6 | released, verified |
| 2–6. Repository resolution, clarification, evaluation | | §3.4–, §5.2– | being added |

## Reproduce Stage 1 in one step

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ghemavardhan441-hash/PCA_2.0/blob/main/notebooks/Stage1_Colab.ipynb)

Click the badge, choose *Runtime → Change runtime type → T4 GPU*, then *Runtime → Run all*. About 5 minutes; no Google Drive, uploads or API keys needed.

Or on your own machine (Python 3.10+; a GPU is optional, CPU takes roughly 20–30 minutes):

```bash
git clone https://github.com/ghemavardhan441-hash/PCA_2.0
cd PCA_2.0
pip install -r requirements.txt
python stage1/reproduce.py
```

`reproduce.py` downloads the trained detector (499 MB, SHA-256 checked), runs every Stage 1 step, writes results and figures to `outputs/stage1/`, and finishes by comparing each number with the value printed in the paper. The last line reads **ALL MATCH** when they agree.

## What is reproduced

| Paper result | Value in the paper | Produced by | Output file (`outputs/stage1/`) |
|---|---|---|---|
| Corpus: 798 prompts; Functional / Parametric / Dependency / Contextual positives; ≥1 ambiguity | 542 / 359 / 250 / 375; 699 | `00_check_inputs.py` | console |
| Validation-tuned thresholds (Table 4) | 0.44 / 0.20 / 0.29 / 0.67 | `04_evaluate.py` | `detector_metrics.json` |
| Table 5: F1 | 0.85 / 0.77 / 0.68 / 0.76, macro 0.766 | `04_evaluate.py` | `detector_metrics.json` |
| Table 5: recall, ROC-AUC, AP | e.g. ROC-AUC 0.801 / 0.843 / 0.829 / 0.820 | `04_evaluate.py` | `detector_metrics.json` |
| Fig. 3 precision / recall / F1 | | `04_evaluate.py` | `fig3_detector_prf1.png` |
| Fig. 4 ROC and precision-recall curves | | `04_evaluate.py` | `fig4_roc_pr_curves.png` |
| Fig. 5 confusion matrices | | `04_evaluate.py` | `fig5_confusion_matrices.png` |
| Directional association (influence) matrix | Fig. 6, bottom right | `05_influence_matrix.py` | `influence_matrix.npy`, `.png` |
| Detected ambiguity instances (Table 6) | 1,655 | `06_run_pipeline.py` | `stage1_full_results.json` |
| Clarification queue after cascade pruning | 1,014 asked, 503 pruned (30.4 %) | `06_run_pipeline.py` | `stage1_full_results.json` |
| Fig. 6 prioritisation, top-k, cascade, α/β sensitivity | | `06_run_pipeline.py` | `fig6_ranking_cascade.png` |
| Per-prompt scores, detected types and ranking | | `06_run_pipeline.py` | `stage1_per_prompt.csv` |
| Check of every number above against the paper | | `07_verify.py` | `verification_report.md` |

Every value the verifier compares is listed in [`stage1/paper_values.json`](stage1/paper_values.json), with the table or figure it comes from.

### Reference run

A complete run of `reproduce.py` on Google Colab (Python 3.13.18, NVIDIA T4, 2026-12-22) gave **ALL MATCH** on all 19 checks. Its outputs, figures, verification report and full `pip freeze` are in [`verified_runs/stage1/`](verified_runs/stage1/), so the results can be inspected without running anything.
The 95 % bootstrap confidence interval of the test macro-F1 (2,000 resamples) is 0.716–0.808.

## Repository layout

```
stage1/
  reproduce.py             runs everything below and checks the result
  download_checkpoint.py   fetches checkpoints/pca_ambiguity_detector.pt (SHA-256 checked)
  00_check_inputs.py       data, checkpoint, label counts, 558/120/120 split
  01_annotate.py           (optional) LLM labelling of the 798 prompts - needs OPENAI_API_KEY
  02_augment.py            (optional) LLM generation of the 530 synthetic training prompts - needs OPENAI_API_KEY
  03_train.py              (optional) retrain the detector
  04_evaluate.py           thresholds, Table 5, Figs. 3-5
  05_influence_matrix.py   influence matrix from the training split
  06_run_pipeline.py       prioritisation, top-k, cascade pruning, Fig. 6
  07_verify.py             compares outputs with paper_values.json
  common.py                configuration, data split, model definition
  paper_values.json        Stage 1 numbers as printed in the paper
data/                      labelled corpus and synthetic training prompts (see data/README.md)
notebooks/                 Stage1_Colab.ipynb
reference_results/stage1/  outputs of the original experiment behind the paper
verified_runs/stage1/      outputs of the reference re-run from this repository
checkpoints/               the detector is downloaded here (not stored in git)
outputs/                   written by the scripts (not stored in git)
```

## Method configuration (Stage 1)

- **Detector:** CodeBERT-base (`microsoft/codebert-base`) encoder, [CLS] → Dropout(0.3) → Linear(768, 256) → ReLU → Dropout(0.3) → Linear(256, 4); sigmoid output per ambiguity type.
- **Training:** 558 corpus training prompts + 530 synthetic prompts; max length 512, batch 16, AdamW (lr 2e-5, weight decay 0.01), 10 % linear warm-up, 18 epochs, BCE-with-logits loss, final-epoch weights.
- **Split:** 70 / 15 / 15, stratified on the four-label combination, `random_state=42` → 558 / 120 / 120.
- **Thresholds:** one per type, grid 0.15–0.84 in steps of 0.01, maximising F1 on the validation split.
- **Influence matrix:** I(t→t') = max(0, P(t'=1 | t=1) − P(t'=1 | t=0)) on the training split, normalised by its maximum.
- **Prioritisation:** rank(t) = 0.6·s_t + 0.4·Σ_{t'≠t} I(t→t'); top-k with k = 3.
- **Cascade pruning:** after resolving t, s_t' ← s_t'·(1 − I(t→t')); t' is dropped when s_t' < τ_t'.

## Trained model

| | |
|---|---|
| File | `checkpoints/pca_ambiguity_detector.pt` (PyTorch `state_dict`) |
| Size | 499,462,188 bytes |
| SHA-256 | `6dad732f60e79dd9a64b5b1e0ab9b2ba000a196e6640d89a298768039283e2ab` |
| Download | [GitHub release `stage1-checkpoint`](https://github.com/ghemavardhan441-hash/PCA_2.0/releases/tag/stage1-checkpoint) (fetched automatically by `reproduce.py`) |

## Retraining (optional)

```bash
python stage1/03_train.py --seed 42
python stage1/04_evaluate.py --model checkpoints/pca_ambiguity_detector_retrained.pt --outdir outputs/stage1_retrained
```

The original training run did not fix PyTorch random seeds, so a retrained detector gives close but not bit-identical numbers. The released checkpoint reproduces the paper exactly.

## Data

`data/annotations_LABELED.xlsx` contains the 798 requirement samples (464 CoderEval, 317 SWE-bench-NF, 17 compact subset) with their ambiguity labels. `data/augmented_all_combined.json` contains the 530 synthetic training prompts. See [`data/README.md`](data/README.md) for provenance.

## Limitations

- **LLM-generated labels.** The 798 corpus labels were produced by `gpt-4o-mini`; the 530 synthetic training prompts were generated and labelled by `gpt-4.1-mini`.
- **Cascade scope.** The 30.4 % reduction is computed in Stage 1 from detector scores (top-3), before repository resolution in Stage 2.
- **α/β sensitivity** uses the first 200 prompts of `annotations_LABELED.xlsx`, as in the original experiment.
- **Small test split** (120 prompts); see the bootstrap confidence intervals above.
- **Third-party data.** The prompts originate from CoderEval and SWE-bench-derived sources and remain subject to their licences.

## Licence

No licence has been chosen yet. Until one is added, all rights are reserved by the authors.

## Note on file names

Some files were renamed from the original experiment for clarity: `best_ambiguity_detector_v3.pt` → `pca_ambiguity_detector.pt` (identical bytes), and `v3_final_results.png`, `v3_roc_pr.png`, `v3_confusion_matrices.png`, `stage1_complete_results.png` → `fig3`–`fig6` in `reference_results/stage1/`. The original `fig3` image also contains comparison panels from an earlier development version of the detector.
