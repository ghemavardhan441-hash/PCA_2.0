# data/

| File | Contents | Used for |
|---|---|---|
| `annotations_LABELED.xlsx` | 798 benchmark prompts (464 CoderEval, 317 SWE-bench-NF, 17 compact subset) with binary labels `func_label`, `param_label`, `dep_label`, `ctx_label` | split 558/120/120 for training, threshold tuning and testing; influence matrix; ranking/cascade over all 798 |
| `augmented_all_combined.json` | 530 synthetic training prompts (400 general + 130 dependency-focused) | training only |
| `augmented_dep_extra.json` | the 130 dependency-focused prompts (subset of the file above) | provenance only |

Labels in `annotations_LABELED.xlsx` were produced by `gpt-4o-mini` with `stage1/01_annotate.py`; synthetic prompts were generated and labelled by `gpt-4.1-mini` with `stage1/02_augment.py`.
Check the licences of CoderEval and SWE-bench before redistributing the prompts.
