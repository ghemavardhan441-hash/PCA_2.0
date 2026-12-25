"""Are the prompt-only labels learnable from the prompt text?

Compares, on the same unique prompts and with grouped 5-fold CV (tasks never split):
  * OLD labels   = majority over the copies of each prompt in the released annotations
  * NEW labels   = majority vote of the three prompt-only LLM annotators (pilot)
and, for each, the predict-every-type baseline, a source-only baseline (CoderEval vs SWE-bench),
TF-IDF + LR and bge-small embeddings + LR (embeddings from diagnose.py's cache).
Also reports how well one LLM annotator predicts another (an agreement ceiling).

Usage: python experiments/stage1_relabel/learnability.py [--pilot verified_runs/stage1_relabel_pilot]
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "stage1")); sys.path.insert(0, os.path.join(ROOT, "experiments", "stage1_task_split"))
os.chdir(ROOT)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import common as C            # noqa: E402
import run_task_split as R    # noqa: E402

K, TYPES = ["func", "param", "dep", "ctx"], ["Functional", "Parametric", "Dependency", "Contextual"]
GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)
BGE_CACHE = "outputs/stage1_task_split/emb_cache/bge_small_1328.npy"


def data(pilot):
    W = pd.read_csv(os.path.join(pilot, "labels_majority.csv"))
    P = pd.read_csv(os.path.join(pilot, "prompts.csv"))[["prompt_id", "prompt"]]
    ann = [c.split("@", 1)[1] for c in W.columns if c.startswith("func@")]
    W = W.dropna(subset=[f"{k}@{a}" for a in ann for k in K]).merge(P, on="prompt_id")
    df = C.load_annotations(C.ANNOTATIONS).reset_index(drop=True)
    groups_rows = R.task_groups(df)
    key = df["prompt"].fillna("").astype(str).map(R.norm)
    first = {}
    for i, k in enumerate(key):
        first.setdefault(k, i)
    W["row"] = W["prompt"].map(lambda t: first[R.norm(t)])
    W["group"] = groups_rows[W["row"].values]
    W["text"] = W["prompt"].astype(str)
    return W, ann


def lr_probs(Xtr, ytr, Xte, Cval):
    if ytr.min() == ytr.max():
        return np.full(Xte.shape[0], float(ytr[0]))
    return LogisticRegression(C=Cval, max_iter=3000, class_weight="balanced").fit(Xtr, ytr).predict_proba(Xte)[:, 1]


def featurize(kind, W, E, tr, te):
    if kind == "source":
        X = pd.get_dummies(W["source"]).values.astype(float); return X[tr], X[te], 1.0
    if kind == "bge":
        s = StandardScaler().fit(E[tr]); return s.transform(E[tr]), s.transform(E[te]), 0.05
    w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, max_features=50000)
    ttr, tte = W["text"].values[tr], W["text"].values[te]
    return hstack([w.fit_transform(ttr), c.fit_transform(ttr)]).tocsr(), hstack([w.transform(tte), c.transform(tte)]).tocsr(), 4.0


def cv(kind, W, Y, E, seeds=(42, 43, 44)):
    out = []
    strat = W["source"].astype(str) + "-" + pd.Series(Y.astype(str).tolist()).str.join("")
    for seed in seeds:
        P, T = np.zeros(Y.shape), np.zeros(Y.shape)
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(W, strat, W["group"]):
            oof = np.zeros((len(tr), 4))
            for itr, ite in GroupKFold(4).split(tr, groups=W["group"].values[tr]):
                Xa, Xb, Cv = featurize(kind, W, E, tr[itr], tr[ite])
                for j in range(4):
                    oof[ite, j] = lr_probs(Xa, Y[tr[itr], j], Xb, Cv)
            thr = [GRID[np.argmax([f1_score(Y[tr, j], oof[:, j] >= t, zero_division=0) for t in GRID])] for j in range(4)]
            Xa, Xb, Cv = featurize(kind, W, E, tr, te)
            for j in range(4):
                P[te, j] = lr_probs(Xa, Y[tr, j], Xb, Cv); T[te, j] = thr[j]
        f = [f1_score(Y[:, j], P[:, j] >= T[:, j]) for j in range(4)]
        auc = [roc_auc_score(Y[:, j], P[:, j]) if 0 < Y[:, j].mean() < 1 else np.nan for j in range(4)]
        ap_ = [average_precision_score(Y[:, j], P[:, j]) if 0 < Y[:, j].mean() < 1 else np.nan for j in range(4)]
        out.append((np.mean(f), f, np.nanmean(auc), auc, ap_))
    m = [o[0] for o in out]
    return {"macro_f1": round(float(np.mean(m)), 3), "sd": round(float(np.std(m, ddof=1)), 3),
            "per_type_f1": dict(zip(TYPES, np.round(np.mean([o[1] for o in out], 0), 3).tolist())),
            "mean_auc": round(float(np.mean([o[2] for o in out])), 3),
            "per_type_auc": dict(zip(TYPES, np.round(np.nanmean([o[3] for o in out], 0), 3).tolist())),
            "per_type_ap": dict(zip(TYPES, np.round(np.nanmean([o[4] for o in out], 0), 3).tolist()))}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pilot", default="verified_runs/stage1_relabel_pilot")
    ap.add_argument("--source", default=None, help="restrict to one benchmark, e.g. coderEval")
    a = ap.parse_args()
    W, ann = data(a.pilot)
    if a.source:
        W = W[W["source"] == a.source].reset_index(drop=True)
    E = np.load(BGE_CACHE)[W["row"].values] if os.path.exists(BGE_CACHE) else None
    label_sets = {"old (released, majority of copies)": np.column_stack([(W[f"old_{k}"] >= .5).astype(int) for k in K]),
                  "new (prompt-only, 3-LLM majority)": W[K].astype(int).values}
    res = {"prompts": int(len(W)), "tasks": int(W["group"].nunique()), "annotators": ann, "results": {}}
    print(f"{len(W)} prompts, {W['group'].nunique()} task groups; grouped 5-fold CV x 3 seeds\n")
    for name, Y in label_sets.items():
        res["results"][name] = r = {}
        r["predict every type"] = {"macro_f1": round(float(np.mean([f1_score(Y[:, j], np.ones(len(Y))) for j in range(4)])), 3),
                                   "prevalence": dict(zip(TYPES, Y.mean(0).round(3).tolist()))}
        for kind in ["source", "tfidf"] + (["bge"] if E is not None else []):
            r[kind] = cv(kind, W, Y, E)
        print(name)
        for k, v in r.items():
            print(f"  {k:20s} macro-F1 {v['macro_f1']:.3f}" + (f" ± {v['sd']:.3f}  AUC {v['mean_auc']:.3f}  F1 {v['per_type_f1']}\n{'':24s}AUC {v['per_type_auc']}  AP {v['per_type_ap']}" if "sd" in v else f"  prevalence {v['prevalence']}"))
    pair = {}
    for i in range(len(ann)):
        for j in range(i + 1, len(ann)):
            pair[f"{ann[i]} vs {ann[j]}"] = round(float(np.mean([f1_score(W[f"{k}@{ann[j]}"], W[f"{k}@{ann[i]}"]) for k in K])), 3)
    res["annotator_vs_annotator_macro_f1"] = pair
    print("\none LLM annotator scored against another (macro-F1):", pair)
    out = os.path.join(a.pilot, f"learnability{'_' + a.source if a.source else ''}.json")
    json.dump(res, open(out, "w"), indent=2)
    print("wrote", out)


if __name__ == "__main__":
    main()
