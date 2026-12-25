"""Direct vs submitted PCA vs fixed PCA (pcainf) on one original track (3 runs each), eligible tasks only.
    python -I experiments/e1/compare_track.py deepseek
    python -I experiments/e1/compare_track.py gem35lite gemini   (harness name, answers-file track name)
"""
import json, os, sys
from math import comb
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
g = sys.argv[1]; tr = sys.argv[2] if len(sys.argv) > 2 else g; H = os.path.join(ROOT, "outputs", "e1", "harness")
L = lambda p: {json.loads(l)["_id"]: any(x["is_pass"] for x in json.loads(l)["generate_results"]) for l in open(p, encoding="utf-8") if l.strip()}
ref = L(os.path.join(ROOT, "outputs", "diag", "reference_all.jsonl_out.jsonl"))
ce = {r["_id"]: r for r in json.load(open(os.environ.get("CODEREVAL_JSON", os.path.join(ROOT, "data", "CoderEval4Python.json")), encoding="utf-8"))["RECORDS"]}
dev = set(open(os.path.join(ROOT, "data", "dev_repositories.txt"), encoding="utf-8").read().split())
B = json.load(open(os.path.join(ROOT, "outputs", "e1", f"informed_dev_{tr}.json"), encoding="utf-8"))
R = {m: [L(os.path.join(H, f"{m}r{r}_{g}.jsonl_out.jsonl")) for r in (1, 2, 3)] for m in ("direct", "pca", "pcainf")}
ids = sorted(s for s in R["pcainf"][0] if ref.get(s) and all(s in d for m in R for d in R[m]))
X = {m: np.array([[d[s] for s in ids] for d in R[m]], float) for m in R}
print(f"{g}: {len(ids)} eligible tasks (of {len(R['pcainf'][0])}), 3 runs")
for m in X:
    pr = 100 * X[m].mean(1); print(f"  {m:8s} {pr.mean():5.2f} ± {pr.std(ddof=1):.2f}   runs {np.round(pr, 2)}")
mc = lambda a, b: 1.0 if a + b == 0 else min(1, 2 * sum(comb(a + b, k) for k in range(min(a, b) + 1)) / 2 ** (a + b))
def ci(d):
    rng = np.random.default_rng(0); bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
    return 100 * d.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)
for a, b in (("pcainf", "direct"), ("pcainf", "pca"), ("pca", "direct")):
    d, lo, hi = ci(X[a].mean(0) - X[b].mean(0)); ya, yb = X[a].mean(0) >= 2 / 3, X[b].mean(0) >= 2 / 3
    w, l = int((ya & ~yb).sum()), int((yb & ~ya).sum()); print(f"  {a} - {b}: {d:+.2f} pp [{lo:+.2f}, {hi:+.2f}]  {w}/{l}  p={mc(w, l):.3f}")
qa = [i for i, s in enumerate(ids) if B[s]["n_pca"] > 0]
print(f"  tasks with questions (n={len(qa)}):", " ".join(f"{m} {100 * X[m][:, qa].mean():.1f}" for m in X))
for name in ("dev", "test"):
    S = [i for i, s in enumerate(ids) if (ce[s]["project"] in dev) == (name == "dev")]
    print(f"  {name} (n={len(S)}):", " ".join(f"{m} {100 * X[m][:, S].mean():.1f}" for m in X))
