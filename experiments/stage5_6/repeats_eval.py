"""Run-to-run stability: Pass@1 of baseline and PCA over 3 independent generation runs (run 1 = main run).
    python -I experiments/stage5_6/repeats_eval.py
"""
import json, os, sys
from math import comb
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
HZ = os.path.join(ROOT, "outputs", "stage6", "harness")
T = [("deepseek", "DeepSeek-V4.1-Flash"), ("gpt", "GPT-4.1-mini"), ("gemini", "Gemini-3.5-Flash-Lite")]
def L(p): return {json.loads(l)["_id"]: any(g["is_pass"] for g in json.loads(l)["generate_results"]) for l in open(p, encoding="utf-8") if l.strip()}
def f(r, c, t): return os.path.join(HZ, (f"{c}_{t}" if r == 1 else f"rep{r}-{c}_{t}") + ".jsonl_out.jsonl")
def mc(b01, b10):
    n = b01 + b10; return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b01, b10) + 1)) / 2 ** n)
rows = ["# Run-to-run stability (3 independent generation runs, T = 0.2)", "",
        "| Model | Baseline Pass@1 (%) mean ± SD | PCA Pass@1 (%) mean ± SD | Δ (pp) mean ± SD | Δ per run | McNemar p per run |", "|---|---|---|---|---|---|"]
pool = {r: ([], []) for r in (1, 2, 3)}
for t, name in T:
    B, P, D, ps = [], [], [], []
    for r in (1, 2, 3):
        b, c = L(f(r, "baseline", t)), L(f(r, "pca", t)); ids = sorted(set(b) & set(c))
        bb = [b[i] for i in ids]; cc = [c[i] for i in ids]; pool[r][0].extend(bb); pool[r][1].extend(cc)
        B.append(100 * np.mean(bb)); P.append(100 * np.mean(cc)); D.append(P[-1] - B[-1])
        ps.append(mc(sum((not x) and y for x, y in zip(bb, cc)), sum(x and not y for x, y in zip(bb, cc))))
    rows.append(f"| {name} | {np.mean(B):.2f} ± {np.std(B, ddof=1):.2f} | {np.mean(P):.2f} ± {np.std(P, ddof=1):.2f} | {np.mean(D):+.2f} ± {np.std(D, ddof=1):.2f} | "
                + ", ".join(f"{d:+.1f}" for d in D) + " | " + ", ".join(f"{p:.2g}" for p in ps) + " |")
B = [100 * np.mean(pool[r][0]) for r in (1, 2, 3)]; P = [100 * np.mean(pool[r][1]) for r in (1, 2, 3)]; D = [p - b for p, b in zip(P, B)]
ps = [mc(sum((not x) and y for x, y in zip(*pool[r])), sum(x and not y for x, y in zip(*pool[r]))) for r in (1, 2, 3)]
rows.append(f"| **Pooled** | {np.mean(B):.2f} ± {np.std(B, ddof=1):.2f} | {np.mean(P):.2f} ± {np.std(P, ddof=1):.2f} | {np.mean(D):+.2f} ± {np.std(D, ddof=1):.2f} | "
            + ", ".join(f"{d:+.1f}" for d in D) + " | " + ", ".join(f"{p:.2g}" for p in ps) + " |")
txt = "\n".join(rows) + "\n"
open(os.path.join(ROOT, "verified_runs", "final_stage6", "repeats.md"), "w", encoding="utf-8", newline="\n").write(txt); sys.stdout.reconfigure(encoding="utf-8"); print(txt)
