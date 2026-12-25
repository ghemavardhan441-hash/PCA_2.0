# Stage 1 side experiment: task-level split

Released split = rows assigned at random (paper). Task-level split = every copy of a task in one split.

## Overlap between evaluation data and training data

| Split | Rows | Tasks | Rows whose task is in train | Rows whose exact prompt is in train |
|---|---|---|---|---|
| released val | 120 | 104 | 109 | 103 |
| released test | 120 | 104 | 108 | 103 |
| task-level val | 119 | 42 | 0 | 0 |
| task-level test | 101 | 38 | 0 | 0 |

Synthetic prompts: 530 (training only). Identical to a benchmark prompt: 0; sharing a function name with one: 0.

Rows with an EMPTY prompt (all labelled with all four types): released split {'train': 13, 'val': 2, 'test': 4}, task-level split {'train': 19, 'val': 0, 'test': 0}. They share one input text, so they form one task group, kept in train.

Trivial baseline (predict every type for every prompt), test macro-F1: released split 0.6394, task-level split 0.6338.

## Test results

| Metric | Paper (released split) | Seed 42 | Seed 43 | Seed 44 | Mean ± SD |
|---|---|---|---|---|---|
| test_macro_f1 | 0.766 | 0.657 | 0.688 | 0.641 | 0.662 ± 0.024 |
| f1_Functional | 0.850 | 0.766 | 0.770 | 0.761 | 0.766 ± 0.005 |
| f1_Parametric | 0.770 | 0.510 | 0.681 | 0.519 | 0.570 ± 0.096 |
| f1_Dependency | 0.680 | 0.557 | 0.525 | 0.552 | 0.545 ± 0.018 |
| f1_Contextual | 0.760 | 0.794 | 0.775 | 0.734 | 0.768 ± 0.030 |
| auc_Functional | 0.801 | 0.484 | 0.546 | 0.543 | 0.524 ± 0.035 |
| auc_Parametric | 0.843 | 0.667 | 0.766 | 0.638 | 0.690 ± 0.067 |
| auc_Dependency | 0.829 | 0.704 | 0.694 | 0.691 | 0.696 ± 0.006 |
| auc_Contextual | 0.820 | 0.747 | 0.707 | 0.715 | 0.723 ± 0.021 |

Per seed: macro-F1 95% bootstrap CI seed 42: [0.5902, 0.7142]; seed 43: [0.6227, 0.7454]; seed 44: [0.5781, 0.6969]
Per seed: macro-F1 on unique test prompts only seed 42: 0.697; seed 43: 0.7601; seed 44: 0.681
Per seed: macro-F1 without empty-prompt rows seed 42: 0.6568; seed 43: 0.6877; seed 44: 0.6415
Per seed: thresholds seed 42: {'Functional': 0.38, 'Parametric': 0.15, 'Dependency': 0.68, 'Contextual': 0.3}; seed 43: {'Functional': 0.47, 'Parametric': 0.15, 'Dependency': 0.35, 'Contextual': 0.2}; seed 44: {'Functional': 0.21, 'Parametric': 0.15, 'Dependency': 0.41, 'Contextual': 0.29}
