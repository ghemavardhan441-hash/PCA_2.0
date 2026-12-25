"""Learning curve: frozen CodeBERT-CLS + LR and TF-IDF + LR, fit set subsampled by task (25/50/75/100%),
val and test folds unchanged. Answers: does more real data raise the score, and for which type?"""
import sys, os, numpy as np, pandas as pd
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO + "/experiments/stage1_relabel")
import train_codebert_cv as T
os.chdir(REPO)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, roc_auc_score
W, Y = T.load(); Yn = Y["new"]
E = np.load("outputs/stage1_relabel_v3_2/emb_cache/codebert_cls_301.npy")
groups = W["group"].values if "group" in W else np.arange(len(W))
def lr(X, y, Xt):
    if y.min() == y.max(): return np.full(len(Xt), float(y[0]))
    return LogisticRegression(C=0.05, max_iter=5000, class_weight="balanced").fit(X, y).predict_proba(Xt)[:, 1]
rows = []
for frac in [0.25, 0.5, 0.75, 1.0]:
    for seed in [42, 43, 44]:
        fo, inner, _ = T.plan(W, Yn, seed)
        rng = np.random.RandomState(seed * 7 + int(frac * 100))
        for feat in ["codebert", "tfidf"]:
            P = np.zeros(Yn.shape); Th = np.zeros(Yn.shape)
            for k in range(T.N_OUTER):
                te = np.where(fo == k)[0]; fit, val = inner[k]
                g = np.unique(groups[fit]); keep = rng.choice(g, max(1, int(round(len(g) * frac))), replace=False)
                fit = fit[np.isin(groups[fit], keep)]
                if feat == "codebert":
                    s = StandardScaler().fit(E[fit]); Xf, Xv, Xt = s.transform(E[fit]), s.transform(E[val]), s.transform(E[te])
                else:
                    v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(W["text"].values[fit])
                    Xf, Xv, Xt = (v.transform(W["text"].values[i]) for i in (fit, val, te))
                for j in range(4):
                    P[te, j] = lr(Xf, Yn[fit, j], Xt); Th[te, j] = T.tune(Yn[val, j], lr(Xf, Yn[fit, j], Xv))
            f1 = [f1_score(Yn[:, j], P[:, j] >= Th[:, j], zero_division=0) for j in range(4)]
            auc = [roc_auc_score(Yn[:, j], P[:, j]) for j in range(4)]
            rows.append(dict(feat=feat, frac=frac, seed=seed, n_fit=len(fit), macro=np.mean(f1), **{f"f1_{k}": f for k, f in zip(T.K, f1)}, **{f"auc_{k}": a for k, a in zip(T.K, auc)}))
            print(feat, frac, seed, round(np.mean(f1), 3), flush=True)
D = pd.DataFrame(rows)
S = D.groupby(["feat", "frac"]).mean(numeric_only=True).drop(columns="seed").round(3)
print(S.to_string())
D.to_csv(os.path.dirname(os.path.abspath(__file__)) + "/learning_curve.csv", index=False)
