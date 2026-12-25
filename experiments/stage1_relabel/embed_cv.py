"""Frozen encoder embeddings + logistic regression on the 301 prompts, same frozen folds as
train_codebert_cv.py (outer test fold, inner fit/val split for the thresholds), same report.

No fine-tuning: each encoder turns a prompt into one vector (mean of the last layer over tokens,
or the first token), and a small logistic regression per type is trained on the fit part.
All settings are fixed in advance (C = 0.05, standardised features, class_weight balanced,
thresholds tuned on the inner validation part), so nothing is chosen on test prompts.

Run (CPU is fine, a few minutes per encoder; embeddings are cached):
  python experiments/stage1_relabel/embed_cv.py
"""
import argparse, glob, os, shutil, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train_codebert_cv as T      # noqa: E402  (sets the working directory to the repo root)
import torch                       # noqa: E402
from sklearn.preprocessing import StandardScaler            # noqa: E402
from sklearn.linear_model import LogisticRegression          # noqa: E402

ENCODERS = {"codebert": "microsoft/codebert-base", "graphcodebert": "microsoft/graphcodebert-base",
            "unixcoder": "microsoft/unixcoder-base", "bge-small": "BAAI/bge-small-en-v1.5"}
CACHE = "outputs/stage1_relabel_v3_2/emb_cache"
C_FIXED = 0.05


def embed(name, texts, pool, max_len=512, bs=8):
    fn = f"{CACHE}/{name}_{pool}_{len(texts)}.npy"
    if os.path.exists(fn):
        return np.load(fn)
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ENCODERS[name]); m = AutoModel.from_pretrained(ENCODERS[name]).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            b = tok(list(texts[i:i + bs]), truncation=True, max_length=max_len, padding=True, return_tensors="pt")
            h = m(**b).last_hidden_state
            if pool == "cls":
                v = h[:, 0]
            else:
                a = b["attention_mask"].unsqueeze(-1).float(); v = (h * a).sum(1) / a.sum(1)
            out.append(v.numpy())
    E = np.vstack(out); os.makedirs(CACHE, exist_ok=True); np.save(fn, E)
    return E


def lr(Xtr, ytr, Xte):
    if ytr.min() == ytr.max():
        return np.full(len(Xte), float(ytr[0]))
    return LogisticRegression(C=C_FIXED, max_iter=5000, class_weight="balanced").fit(Xtr, ytr).predict_proba(Xte)[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", nargs="+", default=list(ENCODERS))
    ap.add_argument("--pools", nargs="+", default=["mean", "cls"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--out", default="outputs/stage1_relabel_v3_2/cv_embeddings")
    ap.add_argument("--with", dest="extra", nargs="*", default=["outputs/stage1_relabel_v3_2/cv_baselines_local"],
                    help="folders whose oof_*.csv are copied in, so the report shows them side by side")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    W, Y = T.load()
    for d in a.extra:
        for f in glob.glob(f"{d}/oof_*.csv"):
            shutil.copy(f, a.out)
    for name in a.encoders:
        for pool in a.pools:
            E = embed(name, W["text"].tolist(), pool)
            print(f"{name}/{pool}: {E.shape}", flush=True)
            method = f"emb-{name}-{pool}"
            for seed in a.seeds:
                fo, inner, frozen = T.plan(W, Y["new"], seed)
                assert frozen, "frozen folds file missing"
                for lab in ("new", "old"):
                    fn = f"{a.out}/oof_{lab}_{method}_seed{seed}.csv"
                    if os.path.exists(fn):
                        continue
                    P, Th = np.zeros(Y[lab].shape), np.zeros(Y[lab].shape)
                    for k in range(T.N_OUTER):
                        te = np.where(fo == k)[0]; fit, val = inner[k]
                        s = StandardScaler().fit(E[fit])
                        Xf, Xv, Xt = s.transform(E[fit]), s.transform(E[val]), s.transform(E[te])
                        for j in range(4):
                            P[te, j] = lr(Xf, Y[lab][fit, j], Xt)
                            Th[te, j] = T.tune(Y[lab][val, j], lr(Xf, Y[lab][fit, j], Xv))
                    o = pd.DataFrame({"prompt_id": W["prompt_id"], "source": W["source"], "fold": fo, "scored": True})
                    for j, k_ in enumerate(T.K):
                        o[f"y_{k_}"], o[f"p_{k_}"], o[f"t_{k_}"] = Y[lab][:, j], P[:, j], Th[:, j]
                    o.to_csv(fn, index=False, lineterminator="\n")
    T.summarize(a.out)


if __name__ == "__main__":
    main()
