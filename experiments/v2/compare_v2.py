"""Compare PCA v2 (fixed evidence + grounded answers) with the submitted-design PCA, against the same three baseline runs.

Run r of PCA v2 is paired with baseline run r (run 1 = main run, runs 2-3 = repeats). Also reported on the HELD-OUT tasks:
tasks from repositories that contain none of the 13 tasks used in the regression analysis that motivated the fixes.
    python -I experiments/v2/compare_v2.py --benchmark <CoderEval4Python.json>
"""
import argparse, json, os, sys
from math import comb
import numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
H1 = os.path.join(ROOT, "outputs", "stage6", "harness"); H2 = os.path.join(ROOT, "outputs", "v2", "stage6", "harness")
T = [("deepseek", "DeepSeek-V4.1-Flash"), ("gpt", "GPT-4.1-mini"), ("gemini", "Gemini-3.5-Flash-Lite")]


def L(p):
    return {json.loads(l)["_id"]: any(g["is_pass"] for g in json.loads(l)["generate_results"]) for l in open(p, encoding="utf-8") if l.strip()}


def old(r, c, t):
    return os.path.join(H1, (f"{c}_{t}" if r == 1 else f"rep{r}-{c}_{t}") + ".jsonl_out.jsonl")


def mc(b01, b10):
    n = b01 + b10
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b01, b10) + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--benchmark", required=True); a = ap.parse_args()
    ce = {r["_id"]: r for r in json.load(open(a.benchmark, encoding="utf-8"))["RECORDS"]}
    D = pd.read_csv(os.path.join(ROOT, "outputs", "stage6", "discordant_cases.csv"))
    seen_repos = {ce[i]["project"] for i in D[D.kind == "reg"].id.unique()}
    out = ["# PCA v2 vs submitted-design PCA (same baseline runs)", "",
           f"Held-out = tasks from the {len(set(ce[i]["project"] for d in (L(old(1, "baseline", t)) for t, _ in T) for i in d)) - len(seen_repos)} repositories not involved in the regression analysis "
           f"(excluded repositories: {', '.join(sorted(seen_repos))}).", ""]
    for scope in ("all", "held-out"):
        out += [f"## {scope} tasks", "", "| Model | Baseline | PCA (submitted design) | PCA v2 | Δ v2 vs baseline | fixed / broken per run (old → v2) | McNemar p v2 per run |",
                "|---|---|---|---|---|---|---|"]
        pool = {r: ([], [], []) for r in (1, 2, 3)}
        for t, name in T:
            B, P, V, fb, ps = [], [], [], [], []
            for r in (1, 2, 3):
                b, c = L(old(r, "baseline", t)), L(old(r, "pca", t)); v = L(os.path.join(H2, f"pcav2r{r}_{t}.jsonl_out.jsonl"))
                ids = sorted(set(b) & set(c) & set(v))
                if scope == "held-out":
                    ids = [i for i in ids if ce[i]["project"] not in seen_repos]
                bb, cc, vv = ([d[i] for i in ids] for d in (b, c, v))
                for k, arr in enumerate((bb, cc, vv)):
                    pool[r][k].extend(arr)
                B.append(100 * np.mean(bb)); P.append(100 * np.mean(cc)); V.append(100 * np.mean(vv))
                f = lambda x, y: (sum((not p) and q for p, q in zip(x, y)), sum(p and not q for p, q in zip(x, y)))
                fo, fv = f(bb, cc), f(bb, vv); fb.append(f"{fo[0]}/{fo[1]} → {fv[0]}/{fv[1]}"); ps.append(mc(*fv))
            d = np.array(V) - np.array(B)
            out.append(f"| {name} (n={len(ids)}) | {np.mean(B):.2f} ± {np.std(B, ddof=1):.2f} | {np.mean(P):.2f} ± {np.std(P, ddof=1):.2f} | "
                       f"{np.mean(V):.2f} ± {np.std(V, ddof=1):.2f} | {d.mean():+.2f} | {'; '.join(fb)} | {', '.join(f'{p:.2g}' for p in ps)} |")
        B = [100 * np.mean(pool[r][0]) for r in (1, 2, 3)]; P = [100 * np.mean(pool[r][1]) for r in (1, 2, 3)]; V = [100 * np.mean(pool[r][2]) for r in (1, 2, 3)]
        f = lambda x, y: (sum((not p) and q for p, q in zip(x, y)), sum(p and not q for p, q in zip(x, y)))
        fb = [f"{f(pool[r][0], pool[r][1])[0]}/{f(pool[r][0], pool[r][1])[1]} → {f(pool[r][0], pool[r][2])[0]}/{f(pool[r][0], pool[r][2])[1]}" for r in (1, 2, 3)]
        ps = [mc(*f(pool[r][0], pool[r][2])) for r in (1, 2, 3)]
        out.append(f"| **Pooled** (n={len(pool[1][0])}) | {np.mean(B):.2f} ± {np.std(B, ddof=1):.2f} | {np.mean(P):.2f} ± {np.std(P, ddof=1):.2f} | "
                   f"{np.mean(V):.2f} ± {np.std(V, ddof=1):.2f} | {np.mean(V) - np.mean(B):+.2f} | {'; '.join(fb)} | {', '.join(f'{p:.2g}' for p in ps)} |")
        out.append("")
    txt = "\n".join(out) + "\n"; dst = os.path.join(ROOT, "verified_runs", "v2_comparison.md")
    open(dst, "w", encoding="utf-8", newline="\n").write(txt); sys.stdout.reconfigure(encoding="utf-8"); print(txt); print("written", dst)


if __name__ == "__main__":
    main()
