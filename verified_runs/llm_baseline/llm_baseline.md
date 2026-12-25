# Zero-shot LLM detectors vs the fine-tuned detector (same 301 prompts, no new API calls)

Reference labels: documented annotation rules, 3-model majority. Human check: 100 prompts, two humans with the same rules.
Chat models marked * also produce the reference labels (one of three votes), so their 'vs majority' is optimistic; compare them on the human columns.

| Detector | n | All 301 vs majority | CoderEval | SWE-bench | vs human A | vs human B | vs A=B cells | F/P/D/C vs A=B |
|---|---|---|---|---|---|---|---|---|
| CodeBERT detector (ours, main) | 301 | 0.675 | 0.718 | 0.399 | 0.603 | 0.613 | 0.620 | 0.51/0.44/0.64/0.89 |
| UniXcoder detector (robustness) | 301 | 0.679 | 0.726 | 0.398 | 0.644 | 0.610 | 0.653 | 0.44/0.59/0.65/0.93 |
| TF-IDF + pool | 301 | 0.616 | 0.654 | 0.364 | 0.562 | 0.578 | 0.591 | 0.48/0.35/0.65/0.89 |
| Predict every type | 301 | 0.526 | 0.575 | 0.415 | 0.461 | 0.519 | 0.455 | 0.39/0.16/0.38/0.89 |
| gemini-2.5-flash (API, plain prompt) | 287 | 0.564 | 0.610 | 0.443 | 0.463 | 0.507 | 0.459 | 0.47/0.18/0.41/0.77 |
| gpt-4.1-mini (API, plain prompt) | 301 | 0.581 | 0.623 | 0.442 | 0.513 | 0.522 | 0.507 | 0.40/0.26/0.53/0.83 |
| deepseekv4.1-flash-1214 (API, plain prompt) | 301 | 0.627 | 0.670 | 0.426 | 0.587 | 0.553 | 0.583 | 0.54/0.27/0.59/0.93 |
| Claude Opus 5.5 (chat, full annotation rules) * | 301 | 0.888 | 0.880 | 0.932 | 0.755 | 0.920 | 0.932 | 0.86/1.00/0.87/0.99 |
| ChatGPT Thinking (chat, full annotation rules) * | 301 | 0.858 | 0.863 | 0.766 | 0.911 | 0.772 | 0.943 | 0.95/0.82/1.00/0.99 |
| Gemini high-thinking (chat, full annotation rules) * | 301 | 0.900 | 0.909 | 0.858 | 0.775 | 0.778 | 0.841 | 0.73/0.67/0.97/1.00 |
| reference: human B as a detector of human A | 100 | | | | 0.761 | 1.000 | | |

## Cost of the API LLM detectors (pilot run, per prompt)

| Model requested | model that answered | mean tokens | median latency (s) |
|---|---|---|---|
| gemini-2.5-flash (API, plain prompt) | gemini-3.5-flash-lite | 614 | 1.3 |
| gpt-4.1-mini (API, plain prompt) | gpt-4.1-mini-2025-04-14 | 585 | 0.8 |
| deepseekv4.1-flash-1214 (API, plain prompt) | deepseekv4.1-flash-1214 | 602 | 0.5 |

The CodeBERT detector runs locally (125M parameters, one forward pass per prompt), with no API cost and no data leaving the machine.
