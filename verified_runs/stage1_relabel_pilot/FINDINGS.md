# Prompt-only relabelling pilot: findings (run 2026-12-23, Colab)

Source: `stage1_relabel_outputs.zip` (SHA-256 prefix f891b8908ce18c06), unpacked here.
Annotators asked: `openai:gpt-4.1-mini`, `gemini:gemini-2.5-flash`, `sarvam:deepseekv4.1-flash-1214`
(temperature 0, prompt text only, same four-type taxonomy as the original annotation).

## 1. Completeness
- 301 unique prompts; **287 labelled by all three**.
- gpt-4.1-mini 0 failures, DeepSeek (Sarvam) 0 failures.
- **Gemini: 14 failures, all `429 RESOURCE_EXHAUSTED`** (free-tier limit of 15 requests/minute).
  Rerunning the script retries exactly these 14 (failed prompts are not cached as done).
- **Model identity:** the provider reported the Gemini model as **`gemini-3.5-flash-lite`** on all
  293 successful calls, although `gemini-2.5-flash` was requested. Google is serving another model
  under that name. Any write-up must name the model that answered, not the one requested.
  gpt-4.1-mini answered as `gpt-4.1-mini-2025-04-14`; DeepSeek as `deepseekv4.1-flash-1214`.
- No API keys in any output file (scanned).

## 2. Agreement between the three LLMs (287 prompts)
| Type | Fleiss κ | All 3 agree | gpt | gemini | deepseek | old labels |
|---|---|---|---|---|---|---|
| Functional | 0.33 | 67% | 0.92 | 0.76 | 0.68 | 0.73 |
| Parametric | 0.31 | 48% | 0.50 | 0.61 | 0.43 | 0.46 |
| Dependency | 0.18 | 40% | 0.44 | 0.61 | 0.17 | 0.32 |
| Contextual | 0.51 | 66% | 0.60 | 0.59 | 0.69 | 0.47 |
(gpt/gemini/deepseek/old columns = share of prompts labelled positive.)

- **Mean Fleiss κ 0.33 = "fair"**, below the 0.41 usually taken as moderate.
  The 10-prompt test (0.55) was optimistic.
- All three agree on all four types for only **28 of 287** prompts.
- The models apply different thresholds: Dependency is positive for 61% (Gemini) vs 17% (DeepSeek).
  That points at the type definitions, not at one bad model.
- **SWE-bench is much worse than CoderEval:** mean pairwise κ 0.19 vs 0.37; Dependency 0.07 and
  Contextual 0.09 on SWE-bench. The majority marks 95% of SWE-bench prompts Contextual.

## 3. Changes against the released labels
| Type | 0→1 | 1→0 | unchanged |
|---|---|---|---|
| Functional | 46 | 23 | 218 |
| Parametric | 32 | 22 | 233 |
| Dependency | 64 | 45 | 178 |
| Contextual | 70 | 21 | 196 |
κ (majority vs released): Functional 0.33, Parametric 0.62, Dependency 0.18, Contextual 0.38.

## 4. Learnability (`learnability.py`, grouped 5-fold CV × 3 seeds, 287 prompts / 267 tasks)
| Labels | Predict every type | Source only | TF-IDF + LR | bge-small + LR | TF-IDF AUC |
|---|---|---|---|---|---|
| Old (released) | 0.651 | 0.669 | 0.658 ± 0.007 | 0.645 | 0.660 |
| **New (prompt-only majority)** | 0.725 | 0.726 | **0.757 ± 0.008** | 0.741 | **0.753** |

- On the old labels a text model cannot beat "which benchmark is it" (0.658 < 0.669).
- On the new labels it can: **+3.1 points over the best trivial baseline, AUC 0.66 → 0.75.**
  The prompt now carries real signal about the label.
- The F1 baselines rose because the new labels are more often positive (e.g. Functional 81%), so
  F1 alone flatters everything; report AUC / AP as well.
- One LLM scored against another reaches macro-F1 0.675–0.764. A simple TF-IDF detector (0.757)
  already matches that, so **label agreement, not the model, is now the ceiling**.

## 5. What this means
Prompt-only labelling fixes the main root cause (labels that depended on unseen context), but
the taxonomy is applied inconsistently even by strong models, especially for Dependency and on
SWE-bench issues. Before retraining the detector on these labels:
1. Rerun Gemini for the 14 failed prompts (slower pacing or a paid key) and record the served model.
2. Tighten the type definitions (decision rules + 1–2 short examples per type, an explicit rule for
   SWE-bench issues), then relabel a 50-prompt calibration set and check that κ rises.
3. Have two people fill the blinded sheets (`human_audit_annotator_A/B.xlsx`, 100 prompts):
   human–human κ and human–LLM κ decide which labels are publishable.
