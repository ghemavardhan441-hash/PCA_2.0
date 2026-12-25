import sys, os, numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "experiments", "stage1_relabel"))
os.chdir(ROOT)
import compare_with_humans as H, ensemble_eval as E
from sklearn.metrics import f1_score
C = sys.argv[1]; K = E.K
def hum(w):
    d = H.human(w).set_index("prompt_id"); return d.rename(columns={f"{k}@{w}": k for k in K})[K].astype(int)
A, Bh = hum("A"), hum("B")
ids = A.index.intersection(Bh.index)
R = {m: s for (l, m), s in E.collect([C]).items() if l == "new"}
agree = (A.loc[ids].values == Bh.loc[ids].values)
want = ["codebert+pool+pw+es+soft+freeze+ht+tag+pst", "codebert+pool", "codebert+pool+pw+es", "codebert+synth", "codebert", "tfidf+pool", "tfidf", "predict every type"]
src = R["tfidf"][42][0].set_index("prompt_id").loc[ids, "source"]
print(f"{len(ids)} prompts with both humans ({src.value_counts().to_dict()}); A=B agreement per type: {agree.mean(0).round(2).tolist()}")
print("| Method (seed ens) | vs model-majority | vs human A | vs human B | vs A=B (agreed cells) | F1 F/P/D/C vs A=B |")
print("|---|---|---|---|---|---|")
for m in want:
    if m not in R: continue
    F, y, p, t = E.ensemble(R[m]); F = F.set_index("prompt_id")
    P = pd.DataFrame((p >= t).astype(int), index=F.index, columns=K).loc[ids]
    Y = pd.DataFrame(y, index=F.index, columns=K).loc[ids]
    def mf(T, mask=None):
        out = []
        for j, k in enumerate(K):
            yy, pp = T[k].values, P[k].values
            if mask is not None: yy, pp = yy[mask[:, j]], pp[mask[:, j]]
            out.append(f1_score(yy, pp, zero_division=0))
        return np.mean(out), out
    d, dd = mf(A.loc[ids], agree)
    print(f"| {m} | {mf(Y)[0]:.3f} | {mf(A.loc[ids])[0]:.3f} | {mf(Bh.loc[ids])[0]:.3f} | {d:.3f} | {'/'.join(f'{x:.2f}' for x in dd)} |")
# reference: how well does one human predict the other / the model majority predict humans
Ymaj = pd.DataFrame(R["tfidf"][42][0].set_index("prompt_id")[[f"y_{k}" for k in K]].values, index=R["tfidf"][42][0]["prompt_id"], columns=K).loc[ids]
def f(T, P_, mask=None):
    o=[]
    for j,k in enumerate(K):
        yy, pp = T[k].values, P_[k].values
        if mask is not None: yy, pp = yy[mask[:, j]], pp[mask[:, j]]
        o.append(f1_score(yy, pp, zero_division=0))
    return np.mean(o)
print(f"| reference: human B as predictor | – | {f(A.loc[ids], Bh.loc[ids]):.3f} | 1.000 | – | |")
print(f"| reference: model-majority labels as predictor | 1.000 | {f(A.loc[ids], Ymaj):.3f} | {f(Bh.loc[ids], Ymaj):.3f} | {f(A.loc[ids], Ymaj, agree):.3f} | |")
