# API usage per stage (from llm_calls.jsonl)

Unparseable log lines skipped: 3

| Step | Model(s) | Successful calls | Mean prompt tokens | Mean completion tokens | Median latency (s) |
|---|---|---|---|---|---|
| Stage 3: question generation | gpt-4.1-mini-2025-04-14 | 215 | 230 | 24 | 1.19 |
| Stage 3: reference questions (evaluation only) | gpt-4.1-mini-2025-04-14 | 136 | 350 | 29 | 1.25 |
| Stage 4: developer-simulated answers | gpt-4.1-mini-2025-04-14 | 419 | 422 | 67 | 1.68 |
| Stage 4: oracle answers (upper bound only) | gpt-4.1-mini-2025-04-14 | 419 | 286 | 66 | 1.65 |
| Stage 6: code generation (deepseek) | deepseekv4.1-flash-1214 | 754 | 248 | 159 | 1.99 |
| Stage 6: code generation (gemini) | gemini-3.5-flash-lite | 795 | 264 | 159 | 1.02 |
| Stage 6: code generation (gpt) | gpt-4.1-mini-2025-04-14 | 758 | 238 | 191 | 2.50 |
