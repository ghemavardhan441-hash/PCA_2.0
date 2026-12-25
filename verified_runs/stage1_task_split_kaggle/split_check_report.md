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

