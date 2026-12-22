# Stage 1 verification report

Generated 2026-12-22 11:58 | device cuda | torch 2.14.1+cu130 | transformers 5.24.1

| Check | Reproduced | Paper | Match |
|---|---|---|---|
| thresholds | `{'Functional': 0.44, 'Parametric': 0.2, 'Dependency': 0.29, 'Contextual': 0.67}` | `{'Functional': 0.44, 'Parametric': 0.2, 'Dependency': 0.29, 'Contextual': 0.67}` | yes |
| test positives | `{'Functional': 82, 'Parametric': 54, 'Dependency': 38, 'Contextual': 57}` | `{'Functional': 82, 'Parametric': 54, 'Dependency': 38, 'Contextual': 57}` | yes |
| confusion [TN,FP,FN,TP] | `{'Functional': [19, 19, 8, 74], 'Parametric': [47, 19, 8, 46], 'Dependency': [68, 14, 11, 27], 'Contextual': [47, 16, 12, 45]}` | `{'Functional': [19, 19, 8, 74], 'Parametric': [47, 19, 8, 46], 'Dependency': [68, 14, 11, 27], 'Contextual': [47, 16, 12, 45]}` | yes |
| f1 (2 dp) | `{'Functional': 0.85, 'Parametric': 0.77, 'Dependency': 0.68, 'Contextual': 0.76}` | `{'Functional': 0.85, 'Parametric': 0.77, 'Dependency': 0.68, 'Contextual': 0.76}` | yes |
| recall (2 dp) | `{'Functional': 0.9, 'Parametric': 0.85, 'Dependency': 0.71, 'Contextual': 0.79}` | `{'Functional': 0.9, 'Parametric': 0.85, 'Dependency': 0.71, 'Contextual': 0.79}` | yes |
| roc_auc (3 dp) | `{'Functional': 0.801, 'Parametric': 0.843, 'Dependency': 0.829, 'Contextual': 0.82}` | `{'Functional': 0.801, 'Parametric': 0.843, 'Dependency': 0.829, 'Contextual': 0.82}` | yes |
| average_precision (3 dp) | `{'Functional': 0.848, 'Parametric': 0.755, 'Dependency': 0.724, 'Contextual': 0.785}` | `{'Functional': 0.848, 'Parametric': 0.755, 'Dependency': 0.724, 'Contextual': 0.785}` | yes |
| macro-F1 (3 dp) | `0.766` | `0.766` | yes |
| influence matrix raw (3 dp) | `[[0.0, 0.254, 0.102, 0.204], [0.224, 0.0, 0.082, 0.063], [0.104, 0.094, 0.0, 0.346], [0.179, 0.063, 0.299, 0.0]]` | `[[0.0, 0.254, 0.102, 0.204], [0.224, 0.0, 0.082, 0.063], [0.104, 0.094, 0.0, 0.346], [0.179, 0.063, 0.299, 0.0]]` | yes |
| influence matrix normalised == reference file (1e-9) | `True` | `True` | yes |
| detected instances | `1655` | `1655` | yes |
| samples with >=1 detection | `705` | `705` | yes |
| after top-k (k=3) | `1517` | `1517` | yes |
| questions after cascade (k=3) | `1014` | `1014` | yes |
| questions saved (k=3) | `503` | `503` | yes |
| cascade reduction % (1 dp) | `30.4` | `30.4` | yes |
| rank-1 distribution | `{'Functional': 421, 'Parametric': 99, 'Dependency': 73, 'Contextual': 112}` | `{'Functional': 421, 'Parametric': 99, 'Dependency': 73, 'Contextual': 112}` | yes |
| k comparison [needed, saved] | `{'1': [705, 0], '2': [896, 317], '3': [1014, 503]}` | `{'1': [705, 0], '2': [896, 317], '3': [1014, 503]}` | yes |
| alpha/beta sensitivity | `[[0.3, 283, 102, 418], [0.4, 276, 109, 418], [0.5, 269, 116, 418], [0.6, 262, 123, 418], [0.7, 254, 131, 418], [0.8, 256, 129, 418], [0.9, 250, 135, 418]]` | `[[0.3, 283, 102, 418], [0.4, 276, 109, 418], [0.5, 269, 116, 418], [0.6, 262, 123, 418], [0.7, 254, 131, 418], [0.8, 256, 129, 418], [0.9, 250, 135, 418]]` | yes |

**Result: ALL MATCH**
