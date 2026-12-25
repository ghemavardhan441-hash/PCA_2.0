"""Per-benchmark thresholds chosen JOINTLY to maximise the pooled (all-prompts) F1 on the inner-validation part
of each fold. Uses only val_*.csv to choose; test probabilities only to score. Compared with the existing rules."""
import sys, os, numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "experiments", "stage1_relabel")); os.chdir(ROOT)
import ensemble_eval as E
K = E.K; G = np.round(np.arange(0.05, 0.96, 0.01), 2)
def f1(tp, fp, fn): d = 2*tp+fp+fn; return 2*tp/d if d else 0.0
def joint(yv, pv, sv):
    """grid search (t_CE, t_SWE) maximising pooled F1 on validation; ties -> closest to the pooled single threshold"""
    ce, sw = sv == "coderEval", sv == "swe-bench"
    def counts(y, p):   # tp, fp, fn for every threshold in G
        P = p[:, None] >= G[None, :]; Y = y[:, None].astype(bool)
        return (P & Y).sum(0), (P & ~Y).sum(0), (~P & Y).sum(0)
    a, b = counts(yv[ce], pv[ce]), counts(yv[sw], pv[sw])
    tp = a[0][:, None] + b[0][None, :]; fp = a[1][:, None] + b[1][None, :]; fn = a[2][:, None] + b[2][None, :]
    d = 2*tp + fp + fn; S = np.where(d > 0, 2*tp/np.maximum(d, 1), 0)
    i, j = np.unravel_index(np.argmax(S), S.shape); return G[i], G[j]
out = {}
for meth in sys.argv[2:]:
    R = {m: s for (l, m), s in E.collect([sys.argv[1]]).items() if l == "new"}[meth]
    seeds = {}
    for s, (D, V) in R.items():
        D = D.copy()
        for k in D["fold"].unique():
            v = V[V.fold == k]; m = D["fold"] == k
            for c in K:
                tc, ts = joint(v[f"y_{c}"].values, v[f"p_{c}"].values, v["source"].values)
                D.loc[m, f"t_{c}"] = np.where(D.loc[m, "source"] == "swe-bench", ts, tc)
        seeds[s] = (D, None)
    Fz, y, p, t = E.ensemble(seeds); sw = Fz["source"].values == "swe-bench"
    pr = p >= t
    def mf(mask): return np.mean([f1((pr[mask, j] & (y[mask, j] == 1)).sum(), (pr[mask, j] & (y[mask, j] == 0)).sum(), (~pr[mask, j] & (y[mask, j] == 1)).sum()) for j in range(4)])
    per = [round(f1((pr[:, j] & (y[:, j] == 1)).sum(), (pr[:, j] & (y[:, j] == 0)).sum(), (~pr[:, j] & (y[:, j] == 1)).sum()), 2) for j in range(4)]
    rng = np.random.default_rng(0); idx = [rng.integers(0, len(y), len(y)) for _ in range(2000)]; bs = E.boot(y, p, t, idx)
    print(f"{meth} [ens, joint thresholds]: all {mf(np.ones(len(y), bool)):.3f} (CI {np.percentile(bs, 2.5):.3f}-{np.percentile(bs, 97.5):.3f}) | "
          f"CoderEval {mf(~sw):.3f} | SWE {mf(sw):.3f} | F/P/D/C {per} | SWE predicted+ per type {pr[sw].sum(0).tolist()}")
