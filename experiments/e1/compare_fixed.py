"""Compare fixed PCA (pcainf) with all E1 methods for one generator: 3-run means, paired CIs, McNemar, groups, splits.
    python -I experiments/e1/compare_fixed.py gpt41
"""
import json, os, sys
from math import comb
import numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
g = sys.argv[1] if len(sys.argv) > 1 else "gpt41mini"
H = os.path.join(ROOT, "outputs", "e1", "harness")
L = lambda p: {json.loads(l)["_id"]: any(x["is_pass"] for x in json.loads(l)["generate_results"]) for l in open(p, encoding="utf-8") if l.strip()}
D = pd.read_csv(os.path.join(ROOT, "outputs", "diag", "rootcause_e1.csv")); D = D[D.eligible].set_index("sid"); ids = list(D.index)
dev = set(open(os.path.join(ROOT, "data", "dev_repositories.txt"), encoding="utf-8").read().split())
ms = ("direct", "pca", "clarifygpt", "clarifygptinf", "rag", "repocoder", "pcainf")
X = {m: np.array([[L(os.path.join(H, f"{m}r{r}_{g}.jsonl_out.jsonl"))[s] for s in ids] for r in (1, 2, 3)], float) for m in ms}
print(f"{g}: Pass@1 %, {len(ids)} eligible tasks, 3 runs")
for m in ms:
    pr = 100 * X[m].mean(1); print(f"  {m:14s} {pr.mean():5.2f} ± {pr.std(ddof=1):.2f}   runs {np.round(pr, 2)}")
mc = lambda a, b: 1.0 if a + b == 0 else min(1, 2 * sum(comb(a + b, k) for k in range(min(a, b) + 1)) / 2 ** (a + b))
def ci(d):
    rng = np.random.default_rng(0); bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
    return 100 * d.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)
print("\npcainf minus each (task-level 3-run mean; McNemar on majority-of-3):")
for b in ms[:-1]:
    d, lo, hi = ci(X["pcainf"].mean(0) - X[b].mean(0)); ya = X["pcainf"].mean(0) >= 2 / 3; yb = X[b].mean(0) >= 2 / 3
    w, l = int((ya & ~yb).sum()), int((yb & ~ya).sum()); print(f"  - {b:14s} {d:+.2f} pp [{lo:+.2f}, {hi:+.2f}]  {w}/{l}  p={mc(w, l):.3f}")
grp = lambda s: ("ctx" if D.loc[s, "pca_has_ctx"] else "") + ("qa" if D.loc[s, "pca_has_qa"] else "") or "none"
print("\nby group:")
for G in ("qa", "ctxqa", "ctx", "none"):
    S = [i for i, s in enumerate(ids) if grp(s) == G]; print(f"  {G:6s} n={len(S):3d}", " ".join(f"{m} {100 * X[m][:, S].mean():.1f}" for m in ms))
print("\nby split:")
for name in ("dev", "test"):
    S = [i for i, s in enumerate(ids) if (D.loc[s, "repo"] in dev) == (name == "dev")]
    print(f"  {name:4s} n={len(S)}", " ".join(f"{m} {100 * X[m][:, S].mean():.1f}" for m in ms))
    for b in ("rag", "repocoder", "clarifygptinf"):
        d, lo, hi = ci(X["pcainf"][:, S].mean(0) - X[b][:, S].mean(0)); print(f"     pcainf - {b}: {d:+.2f} [{lo:+.2f}, {hi:+.2f}]")
