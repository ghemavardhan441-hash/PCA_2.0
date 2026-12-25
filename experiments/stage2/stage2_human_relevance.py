"""Score the two human relevance sheets for repository-supported snippets (Stage 2).
    python -I experiments/stage2/stage2_human_relevance.py
"""
import os, sys, numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
F = [os.path.join(ROOT, "data", "human_stage2", f"stage2_relevance_rater{i}.xlsx") for i in (1, 2)]
key = pd.read_csv(os.path.join(ROOT, "verified_runs", "final_stage2", "stage2_human_relevance_key_DO_NOT_SEND.csv"))
def yn(f):
    x = pd.read_excel(f, sheet_name="items")
    return x["item"].tolist(), x["relevant_yes_no"].astype(str).str.strip().str.lower().str[0].map({"y": 1, "n": 0}).values
i1, a = yn(F[0]); i2, b = yn(F[1]); assert i1 == i2 == key["item"].tolist()
key["r1"], key["r2"] = a, b; key["both"] = (a + b == 2).astype(int); key["mean"] = (a + b) / 2
names = {"func": "Functional", "param": "Parametric", "dep": "Dependency", "ctx": "Contextual"}
L = ["# Human check of repository-supported snippets (Stage 2)", "",
     f"{len(key)} repository-supported snippets (stratified by type), two independent raters, question: does the snippet supply the missing information?", "",
     f"Agreement: {int((a == b).sum())}/{len(a)} ({(a == b).mean():.0%}), Cohen's kappa {cohen_kappa_score(a, b):.2f}", "",
     "| Ambiguity type | n | Rater 1 yes (%) | Rater 2 yes (%) | Mean (%) | Both yes (%) |", "|---|---|---|---|---|---|"]
for t in ["func", "param", "dep", "ctx"]:
    g = key[key.type == t]
    L.append(f"| {names[t]} | {len(g)} | {100*g.r1.mean():.0f} | {100*g.r2.mean():.0f} | {100*g['mean'].mean():.0f} | {100*g.both.mean():.0f} |")
L.append(f"| **All** | {len(key)} | {100*key.r1.mean():.0f} | {100*key.r2.mean():.0f} | {100*key['mean'].mean():.0f} | {100*key.both.mean():.0f} |")
for lo, hi in [(0.45, 0.55), (0.55, 1.01)]:
    g = key[(key.sim >= lo) & (key.sim < hi)]
    L.append(f"\nSimilarity {lo:.2f}-{min(hi,1):.2f}: n={len(g)}, judged relevant (mean of raters) {100*g['mean'].mean():.0f}%")
open(os.path.join(ROOT, "verified_runs", "final_stage2", "stage2_human_relevance.md"), "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
sys.stdout.reconfigure(encoding="utf-8", errors="replace"); print("\n".join(L))
