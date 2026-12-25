"""Why does the Stage 1 detector score only ~0.66 macro-F1 on unseen tasks?

CPU-only diagnostics on the 798 benchmark prompts, evaluated with grouped 5-fold
cross-validation (every copy of a task stays in one fold, same grouping as
run_task_split.py), so each number uses all 798 rows as test data once.

  1. Label ceiling: predict each copy of a prompt from the labels of its other copies.
  2. Cheap models on frozen features (TF-IDF, sentence embeddings, frozen CodeBERT),
     each trained four ways: real prompts only / + the 530 synthetic prompts /
     consensus labels / both. Thresholds are tuned on inner grouped folds of the
     training part only. All scores are against the original (raw) labels.

Usage:  python experiments/stage1_task_split/diagnose.py [--models tfidf bge codebert]
Writes outputs/stage1_task_split/diagnose.json and diagnose.md
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "stage1")); sys.path.insert(0, HERE)
import common as C                     # noqa: E402  (chdirs to repo root)
import run_task_split as R             # noqa: E402

L, TYPES = C.LABEL_COLS, ["Functional", "Parametric", "Dependency", "Contextual"]
OUT = "outputs/stage1_task_split"
CACHE = os.path.join(OUT, "emb_cache"); os.makedirs(CACHE, exist_ok=True)
GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)


def load():
    df = C.load_annotations(C.ANNOTATIONS).reset_index(drop=True)
    df["text"] = df["prompt"].fillna("nan").astype(str)
    aug = pd.DataFrame(json.load(open(C.AUGMENTED, encoding="utf-8")))
    aug = aug.rename(columns=dict(zip(["func", "param", "dep", "ctx"], L)))
    aug["text"] = aug["prompt"].astype(str)
    groups = R.task_groups(df)
    # consensus label = majority vote over all copies with the same prompt text (ties -> 1)
    key = df["text"].map(R.norm)
    cons = df.groupby(key)[L].transform("mean").ge(0.5).astype(int)
    return df, aug, groups, cons


def ceiling(df):
    key = df["text"].map(R.norm)
    y, yh = [], []
    for k, x in df[key.str.len() > 0].groupby(key[key.str.len() > 0]):
        if len(x) < 2 or k == "nan":
            continue
        for i in range(len(x)):
            y.append(x.iloc[i][L].values.astype(int))
            yh.append((x.drop(x.index[i])[L].values.mean(0) >= 0.5).astype(int))
    y, yh = np.array(y), np.array(yh)
    f = [f1_score(y[:, j], yh[:, j]) for j in range(4)]
    return {"rows": len(y), "per_type_f1": dict(zip(TYPES, np.round(f, 3).tolist())), "macro_f1": round(float(np.mean(f)), 4)}


# ── features ────────────────────────────────────────────────────────────────
def embed(name, texts, tag, max_len):
    path = os.path.join(CACHE, f"{tag}_{len(texts)}.npy")
    if os.path.exists(path):
        return np.load(path)
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok, model = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 16):
            b = tok(texts[i:i + 16], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
            h = model(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            out.append(((h * m).sum(1) / m.sum(1)).numpy())
            print(f"  {tag}: {min(i + 16, len(texts))}/{len(texts)}", end="\r", flush=True)
    E = np.vstack(out); np.save(path, E); print()
    return E


def features(kind, real_text, aug_text):
    allt = list(real_text) + list(aug_text)
    if kind == "tfidf":
        return None, allt                       # fitted per fold
    if kind == "bge":
        E = embed("BAAI/bge-small-en-v1.5", allt, "bge_small", 512)
    elif kind == "codebert":
        E = embed("microsoft/codebert-base", allt, "codebert_frozen", 512)
    return E, allt


def fit_predict(kind, E, texts, tr, te, Y):
    """Train one logistic regression per type on rows tr, return probabilities for rows te."""
    if kind == "tfidf":
        w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, max_features=50000)
        t_tr = [texts[i] for i in tr]; t_te = [texts[i] for i in te]
        Xtr = hstack([w.fit_transform(t_tr), c.fit_transform(t_tr)]).tocsr()
        Xte = hstack([w.transform(t_te), c.transform(t_te)]).tocsr()
        Cval = 4.0
    else:
        s = StandardScaler().fit(E[tr]); Xtr, Xte = s.transform(E[tr]), s.transform(E[te]); Cval = 0.05
    P = np.zeros((len(te), 4))
    for j in range(4):
        y = Y[tr, j]
        if y.min() == y.max():
            P[:, j] = y[0]; continue
        m = LogisticRegression(C=Cval, max_iter=3000, class_weight="balanced").fit(Xtr, y)
        P[:, j] = m.predict_proba(Xte)[:, 1]
    return P


def run_variant(kind, E, texts, df, aug, groups, cons, use_aug, use_cons, seed=42):
    n = len(df); Yraw = df[L].values.astype(int)
    Ytrain_real = (cons.values if use_cons else Yraw)
    Yall = np.vstack([Ytrain_real, aug[L].values.astype(int)])
    aug_idx = np.arange(n, n + len(aug))
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    P = np.zeros((n, 4)); T = np.zeros((n, 4))
    for tr, te in outer.split(df, df["label_combo"], groups):
        # thresholds from inner grouped folds on the training part only
        inner = GroupKFold(n_splits=4)
        oof = np.zeros((len(tr), 4))
        for itr, ite in inner.split(tr, groups=groups[tr]):
            a = tr[itr]; a = np.concatenate([a, aug_idx]) if use_aug else a
            oof[ite] = fit_predict(kind, E, texts, a, tr[ite], Yall)
        thr = [GRID[np.argmax([f1_score(Yraw[tr, j], oof[:, j] >= t, zero_division=0) for t in GRID])] for j in range(4)]
        a = np.concatenate([tr, aug_idx]) if use_aug else tr
        P[te] = fit_predict(kind, E, texts, a, te, Yall); T[te] = thr
    f = [f1_score(Yraw[:, j], P[:, j] >= T[:, j]) for j in range(4)]
    auc = [roc_auc_score(Yraw[:, j], P[:, j]) for j in range(4)]
    return {"macro_f1": round(float(np.mean(f)), 4), "per_type_f1": dict(zip(TYPES, np.round(f, 3).tolist())),
            "auc": dict(zip(TYPES, np.round(auc, 3).tolist())), "mean_auc": round(float(np.mean(auc)), 4)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--models", nargs="+", default=["tfidf", "bge", "codebert"])
    a = ap.parse_args()
    df, aug, groups, cons = load()
    jpath = os.path.join(OUT, "diagnose.json")
    res = json.load(open(jpath)) if os.path.exists(jpath) else {}   # keep results of earlier --models runs
    res["ceiling"] = ceiling(df)
    Yraw = df[L].values
    res["all_positive"] = round(float(np.mean([f1_score(Yraw[:, j], np.ones(len(df))) for j in range(4)])), 4)
    res["consensus_changes_labels"] = int((cons.values != Yraw).sum())
    print("ceiling", res["ceiling"]["macro_f1"], "| all-positive", res["all_positive"])
    for kind in a.models:
        E, texts = features(kind, df["text"], aug["text"])
        for use_aug in (False, True):
            for use_cons in (False, True):
                name = f"{kind} | {'real+synthetic' if use_aug else 'real only'} | {'consensus' if use_cons else 'raw'} labels"
                r = run_variant(kind, E, texts, df, aug, groups, cons, use_aug, use_cons)
                res[name] = r
                print(f"{name:55s} macro-F1 {r['macro_f1']:.3f}  meanAUC {r['mean_auc']:.3f}  {r['per_type_f1']}", flush=True)
    json.dump(res, open(os.path.join(OUT, "diagnose.json"), "w"), indent=2)
    lines = ["# Stage 1 diagnostics (grouped 5-fold CV over all 798 prompts, raw labels)", "",
             f"- Label ceiling (predict a copy from its other copies): **{res['ceiling']['macro_f1']}** {res['ceiling']['per_type_f1']}",
             f"- Predict-every-type baseline: **{res['all_positive']}**", "",
             "| Features | Training data | Labels | Macro-F1 | Mean AUC | F | P | D | C |", "|---|---|---|---|---|---|---|---|---|"]
    for k, r in res.items():
        if "|" in k:
            f_, d_, l_ = [x.strip() for x in k.split("|")]
            p = r["per_type_f1"]
            lines.append(f"| {f_} | {d_} | {l_} | {r['macro_f1']:.3f} | {r['mean_auc']:.3f} | {p['Functional']} | {p['Parametric']} | {p['Dependency']} | {p['Contextual']} |")
    open(os.path.join(OUT, "diagnose.md"), "w").write("\n".join(lines) + "\n")
    print("wrote", os.path.join(OUT, "diagnose.md"))


if __name__ == "__main__":
    main()
