import sys, os, numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "experiments", "stage1_relabel"))
os.chdir(ROOT)
import ensemble_eval as E
from sklearn.metrics import f1_score
C = sys.argv[1]; K = E.K
P = pd.read_csv("outputs/stage1_relabel_v3_2/prompts.csv") if os.path.exists("outputs/stage1_relabel_v3_2/prompts.csv") else None
print("prompts.csv columns:", list(P.columns) if P is not None else None)
R = {m: s for (l, m), s in E.collect([C]).items() if l == "new"}
F, y, p, t = E.ensemble(R["codebert+pool+pw+es+soft+freeze+ht+tag+pst"])
src = F["source"].values
for s in ("coderEval", "swe-bench"):
    m = src == s
    print(f"\n== {s}: n={m.sum()}  positives per type F/P/D/C: {y[m].sum(0).tolist()}  rate {y[m].mean(0).round(2).tolist()}")
    pat = pd.Series(["".join(map(str, r)) for r in y[m]]).value_counts().head(6)
    print("   label patterns (F P D C):", pat.to_dict())
    pred = (p >= t)[m]
    for j, k in enumerate(K):
        tp = int((pred[:, j] & (y[m][:, j] == 1)).sum()); fp = int((pred[:, j] & (y[m][:, j] == 0)).sum()); fn = int((~pred[:, j] & (y[m][:, j] == 1)).sum())
        print(f"   {k:5s} pos {int(y[m][:, j].sum()):3d}  predicted+ {int(pred[:, j].sum()):3d}  TP {tp:3d} FP {fp:3d} FN {fn:3d}  F1 {f1_score(y[m][:, j], pred[:, j], zero_division=0):.2f}")
if P is not None:
    tc = [c for c in P.columns if c in ("prompt", "text", "input_text")][0]
    P = P.set_index("prompt_id")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("microsoft/codebert-base")
    L = P.loc[F["prompt_id"], tc].astype(str).map(lambda x: len(tok(x, add_special_tokens=False)["input_ids"]))
    for s in ("coderEval", "swe-bench"):
        l = L.values[src == s]
        print(f"{s}: tokens median {int(np.median(l))}, 90th pct {int(np.percentile(l, 90))}, share > 510 tokens {np.mean(l > 510):.2f}")
