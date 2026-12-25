"""Compare PCA variants on a repository split (dev or test) against the same baseline runs.
    python -I experiments/v3/dev_compare.py --benchmark <CoderEval4Python.json> --split dev|test [--variants pca,pcav2,pcav3,...]
Variant files: pca = outputs/stage6/harness (runs 1-3), pcavN = outputs/vN/stage6/harness/pcavNr<run>_<track>.
Eligible tasks only (the reference implementation passes the harness). Paired over tasks present in every variant.
"""
import argparse, glob, json, os, re, sys
from math import comb
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
H1 = os.path.join(ROOT, "outputs", "stage6", "harness")
T = [("deepseek", "DeepSeek"), ("gpt", "GPT-4.1-mini"), ("gemini", "Gemini")]


def L(p):
    return {json.loads(l)["_id"]: any(g["is_pass"] for g in json.loads(l)["generate_results"]) for l in open(p, encoding="utf-8") if l.strip()}


def runs(var, t):
    if var in ("baseline", "pca"):
        return [L(os.path.join(H1, (f"{var}_{t}" if r == 1 else f"rep{r}-{var}_{t}") + ".jsonl_out.jsonl")) for r in (1, 2, 3)]
    v = re.match(r"pcav(\d+)", var).group(1)
    fs = sorted(f for f in glob.glob(os.path.join(ROOT, "outputs", f"v{v}", "stage6", "harness", f"{var}r*_{t}.jsonl_out.jsonl"))
                if re.fullmatch(re.escape(var) + r"r\d+_" + t + r"\.jsonl_out\.jsonl", os.path.basename(f)))
    return [L(f) for f in fs]


def mc(a, b):
    n = a + b
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--benchmark", required=True); ap.add_argument("--split", default="dev")
    ap.add_argument("--variants", default="pca,pcav2,pcav3"); a = ap.parse_args()
    ce = {r["_id"]: r for r in json.load(open(a.benchmark, encoding="utf-8"))["RECORDS"]}
    dev = set(open(os.path.join(ROOT, "data", "dev_repositories.txt")).read().split())
    ref = L(os.path.join(ROOT, "outputs", "diag", "reference_all.jsonl_out.jsonl")); elig = {i for i, v in ref.items() if v}
    V = ["baseline"] + a.variants.split(",")
    out = [f"# {a.split} split, eligible tasks (reference passes); mean Pass@1 (%) over available runs, Δ vs baseline mean", "",
           "| Model | n | " + " | ".join(f"{v} (runs)" for v in V) + " | " + " | ".join(f"fixed/broken {v} (per run)" for v in V[1:]) + " |",
           "|---|---|" + "---|" * (2 * len(V) - 1)]
    pool = {v: [] for v in V}; fbp = {v: [] for v in V[1:]}
    for t, name in T:
        R = {v: runs(v, t) for v in V}
        ids = set.intersection(*[set(r) for v in V for r in R[v]])
        ids = sorted(i for i in ids if i in elig and ((ce[i]["project"] in dev) == (a.split == "dev")))
        row = [name, str(len(ids))]; fb = []
        for v in V:
            m = [100 * np.mean([r[i] for i in ids]) for r in R[v]]; pool[v].append((len(ids), m))
            row.append(f"{np.mean(m):.2f} ({len(m)})")
        for v in V[1:]:
            per = []
            for k, r in enumerate(R[v]):
                b = R["baseline"][k]
                per.append((sum((not b[i]) and r[i] for i in ids), sum(b[i] and not r[i] for i in ids)))
            fbp[v].append(per); fb.append("; ".join(f"{x}/{y}" for x, y in per))
        out.append("| " + " | ".join(row + fb) + " |")
    row = ["**Pooled**", str(sum(n for n, _ in pool["baseline"]))]
    for v in V:
        tot = sum(n for n, _ in pool[v]); row.append(f"{sum(n * np.mean(m) for n, m in pool[v]) / tot:.2f}")
    fb = []
    for v in V[1:]:
        k = min(len(p) for p in fbp[v]); s = [(sum(p[j][0] for p in fbp[v]), sum(p[j][1] for p in fbp[v])) for j in range(k)]
        fb.append("; ".join(f"{x}/{y} (p={mc(x, y):.2g})" for x, y in s))
    out.append("| " + " | ".join(row + fb) + " |")
    txt = "\n".join(out) + "\n"; sys.stdout.reconfigure(encoding="utf-8"); print(txt)
    open(os.path.join(ROOT, "verified_runs", f"variants_{a.split}.md"), "w", encoding="utf-8", newline="\n").write(txt)


if __name__ == "__main__":
    main()
