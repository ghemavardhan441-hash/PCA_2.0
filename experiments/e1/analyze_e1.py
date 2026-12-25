"""E1/E2 tables from the harness results (TA plan, sections 2, 3 and 7).

Eligible matched tasks only (reference passes the harness; same task list for every method and generator).
  * E1: Pass@1 (%) mean +- SD over 3 runs per method and generator; unweighted mean across generators.
  * E2: PCA vs direct per generator: gain (pp), paired 95% CI from a bootstrap over TASKS (2,000 resamples; a task's three
    runs stay together, ties included), exact McNemar p on run-pooled outcomes (per-task majority over runs).
  * Added value: PCA vs each comparator, same paired bootstrap.
  * Paired outcome table per generator and comparator, summed over the 3 runs (each row sums to 3 x N).
  * Cost: generation calls, input and output tokens per task (generation only; clarification costs reported separately).
    python -I experiments/e1/analyze_e1.py
"""
import json, os, sys, collections
from math import comb
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
HZ = os.path.join(ROOT, "outputs", "e1", "harness")
GENS = [("gpt41mini", "GPT-4.1-mini (G1, original)"), ("gpt41", "GPT-4.1 (G2)"), ("gem4neon", "Gemini 4 Neon (G3)")]
METHODS = [("direct", "Direct generation"), ("rag", "Standard RAG"), ("clarifygpt", "ClarifyGPT (adapted)"), ("repocoder", "RepoCoder"), ("pca", "Full PCA")]
RUNS = (1, 2, 3)


def L(p):
    return {json.loads(l)["_id"]: any(g["is_pass"] for g in json.loads(l)["generate_results"]) for l in open(p, encoding="utf-8") if l.strip()}


def mc(a, b):
    n = a + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n)


def boot(x, y, B=2000, seed=0):
    """x, y: arrays (tasks x runs) of 0/1; CI of mean(y) - mean(x) in pp, resampling tasks."""
    rng = np.random.default_rng(seed); d = (y.mean(1) - x.mean(1)); n = len(d)
    bs = [d[rng.integers(0, n, n)].mean() for _ in range(B)]
    return 100 * d.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)


def main():
    ref = L(os.path.join(ROOT, "outputs", "diag", "reference_all.jsonl_out.jsonl")); elig = {i for i, v in ref.items() if v}
    R = {}
    for g, _ in GENS:
        for m, _ in METHODS:
            fs = [os.path.join(HZ, f"{m}r{r}_{g}.jsonl_out.jsonl") for r in RUNS]
            if all(os.path.exists(f) for f in fs):
                R[(g, m)] = [L(f) for f in fs]
    ids = set(elig)
    for v in R.values():
        for d in v:
            ids &= set(d)
    ids = sorted(ids); N = len(ids)
    A = {k: np.array([[d[i] for d in v] for i in ids], dtype=float) for k, v in R.items()}
    out = [f"# E1 / E2 results (CoderEval-Python, {N} eligible matched tasks, 3 runs, T = 0.2, n = 1)", "",
           "## E1. Pass@1 (%) by method and generator (mean ± SD over 3 runs)", "",
           "| Method | " + " | ".join(n for _, n in GENS) + " | Mean |", "|---|" + "---|" * (len(GENS) + 1)]
    for m, mn in METHODS:
        cells, means = [], []
        for g, _ in GENS:
            if (g, m) in A:
                pr = 100 * A[(g, m)].mean(0); cells.append(f"{pr.mean():.2f} ± {pr.std(ddof=1):.2f}"); means.append(pr.mean())
            else:
                cells.append("not run")
        out.append(f"| {mn} | " + " | ".join(cells) + f" | {np.mean(means):.2f} |" if len(means) == len(GENS) else f"| {mn} | " + " | ".join(cells) + " | — |")
    out += ["", "## E2. Does PCA improve on direct generation?", "",
            "| Model | N | Direct (%) | PCA (%) | Gain (pp) | 95% CI (pp) | McNemar p (task-level, majority of runs) |", "|---|---|---|---|---|---|---|"]
    for g, gn in GENS:
        if (g, "direct") in A and (g, "pca") in A:
            x, y = A[(g, "direct")], A[(g, "pca")]; d, lo, hi = boot(x, y)
            xm, ym = x.mean(1) >= 0.5, y.mean(1) >= 0.5
            out.append(f"| {gn} | {N} | {100 * x.mean():.2f} | {100 * y.mean():.2f} | {d:+.2f} | [{lo:+.2f}, {hi:+.2f}] | "
                       f"{mc(int((~xm & ym).sum()), int((xm & ~ym).sum())):.3g} |")
    out += ["", "## Added value of PCA over each comparator (paired, tasks resampled)", "",
            "| Comparator | " + " | ".join(n for _, n in GENS) + " |", "|---|" + "---|" * len(GENS)]
    for m, mn in METHODS[:-1]:
        cells = []
        for g, _ in GENS:
            if (g, m) in A and (g, "pca") in A:
                d, lo, hi = boot(A[(g, m)], A[(g, "pca")]); cells.append(f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]")
            else:
                cells.append("—")
        out.append(f"| PCA − {mn} | " + " | ".join(cells) + " |")
    out += ["", "## Paired outcomes, summed over 3 runs (each row sums to 3 × N)", "",
            "| Generator | Comparator | Both pass | Both fail | PCA only passes | Comparator only passes | Total |", "|---|---|---|---|---|---|---|"]
    for g, gn in GENS:
        for m, mn in METHODS[:-1]:
            if (g, m) in A and (g, "pca") in A:
                x, y = A[(g, m)].astype(bool), A[(g, "pca")].astype(bool)
                out.append(f"| {gn} | {mn} | {int((x & y).sum())} | {int((~x & ~y).sum())} | {int((~x & y).sum())} | {int((x & ~y).sum())} | {x.size} |")
    # generation cost from the call logs
    C = collections.defaultdict(lambda: [0, 0, 0])
    for fn in (os.path.join(ROOT, "outputs", "e1", "llm_calls_e1.jsonl"), os.path.join(ROOT, "outputs", "e1", "llm_calls_e1_neon.jsonl")):
        if os.path.exists(fn):
            for l in open(fn, encoding="utf-8"):
                try:
                    x = json.loads(l)
                except Exception:
                    continue
                mt = x.get("meta") or {}
                k = (mt.get("generator"), mt.get("condition"))
                if k[0]:
                    C[k][0] += 1; C[k][1] += x.get("prompt_tokens") or 0; C[k][2] += x.get("completion_tokens") or 0
    if C:
        out += ["", "## Generation cost per task (E1 runs only; clarification and indexing costs are separate)", "",
                "| Generator | Method | Calls / task | Input tokens / task | Output tokens / task |", "|---|---|---|---|---|"]
        for (g, m), (n, pi, po) in sorted(C.items()):
            per = 152 * 3
            out.append(f"| {g} | {m} | {n / per:.2f} | {pi / per:.0f} | {po / per:.0f} |")
    txt = "\n".join(out) + "\n"; sys.stdout.reconfigure(encoding="utf-8"); print(txt)
    open(os.path.join(ROOT, "verified_runs", "E1_E2_results.md"), "w", encoding="utf-8", newline="\n").write(txt)


if __name__ == "__main__":
    main()
