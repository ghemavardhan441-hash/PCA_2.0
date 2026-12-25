# test split, eligible tasks (reference passes); mean Pass@1 (%) over available runs, Δ vs baseline mean

| Model | n | baseline (runs) | pca (runs) | fixed/broken pca (per run) |
|---|---|---|---|---|
| DeepSeek | 64 | 9.90 (3) | 11.46 (3) | 2/0; 0/0; 1/0 |
| GPT-4.1-mini | 64 | 9.38 (3) | 12.50 (3) | 2/0; 2/0; 2/0 |
| Gemini | 70 | 11.43 (3) | 15.71 (3) | 3/0; 3/0; 3/0 |
| **Pooled** | 198 | 10.27 | 13.30 | 7/0 (p=0.016); 5/0 (p=0.062); 6/0 (p=0.031) |
