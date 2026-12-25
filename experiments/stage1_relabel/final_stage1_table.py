"""Final Stage 1 table: key detectors, CodeBERT+UniXcoder fusion, 3-type SWE-bench score, human scores, paired tests.

Fusion = per seed, average the two models' probabilities; thresholds tuned on the averaged VALIDATION probabilities
(per benchmark, same as +pst); then the three seeds are averaged. No test labels are used for any choice.
"3-type" = macro-F1 over Functional, Dependency, Contextual (Parametric left out because SWE-bench has 3 positives).

    python -I experiments/stage1_relabel/final_stage1_table.py --runs verified_runs/param_swepool \
        --a <human A v3.2 xlsx> --b <human B v3.2 xlsx> [--out verified_runs/final_stage1]
"""
import argparse, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import ensemble_eval as E
from score_human_check_v32 import read

K = E.K
T = "+pool+pw+es+soft+freeze+ht+tag+pst"
TS = "+pool+swepool+pw+es+soft+freeze+ht+tag+pst"
ROWS = [("CodeBERT main (pre-declared)", "codebert" + T), ("CodeBERT + SWE pool", "codebert" + TS),
        ("UniXcoder", "unixcoder" + T), ("UniXcoder + SWE pool", "unixcoder" + TS),
        ("FUSE:CodeBERT + UniXcoder (both + SWE pool)", ("codebert" + TS, "unixcoder" + TS)),
        ("FUSE:CodeBERT main + UniXcoder + SWE pool", ("codebert" + T, "unixcoder" + TS)),
        ("CodeBERT + pool (plain)", "codebert+pool"), ("TF-IDF + pool", "tfidf+pool"),
        ("TF-IDF + pool + SWE pool", "tfidf+pool+swepool"), ("Source only", "source"), ("Predict every type", "predict every type")]


def f1s(y, P):
    return [f1_score(y[:, j], P[:, j], zero_division=0) for j in range(4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "verified_runs", "final_stage1"))
    a = ap.parse_args()
    R = {m: s for (l, m), s in E.collect(a.runs).items() if l == "new"}
    res = {}
    for name, m in ROWS:
        if isinstance(m, tuple):
            if not all(x in R for x in m):
                continue
            parts = [E.fuse_seed(R[m[0]][s], R[m[1]][s], True) for s in sorted(R[m[0]])]
            ids = parts[0][0]["prompt_id"].values
            al = [pd.DataFrame(np.hstack([p[1], p[2], p[3]]), index=p[0]["prompt_id"].values).loc[ids].values for p in parts]
            y = al[0][:, :4]; p = np.mean([x[:, 4:8] for x in al], 0); t = np.mean([x[:, 8:] for x in al], 0)
            F = parts[0][0]
        elif m in R:
            F, y, p, t = E.ensemble(R[m])
        else:
            continue
        res[name.replace("FUSE:", "")] = (F["prompt_id"].values, F["source"].values, y.astype(int), (p >= t).astype(int), p, t)

    A, Bh = read(a.a), read(a.b)
    h = A.index
    agree = A.loc[h, K].values == Bh.loc[h, K].values
    rng = np.random.default_rng(0)
    L = ["# Final Stage 1 detector table (301 real prompts, grouped 5-fold CV by task, 3 seeds, thresholds from validation only)", "",
         "| Detector | All 301 | 95% CI | CoderEval (192) | SWE-bench (109) | SWE-bench 3-type (F/D/C) | F1 F/P/D/C (all) | vs human A | vs human B | vs A=B cells |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for name, (ids, src, y, P, p, t) in res.items():
        allf = f1s(y, P)
        idx = rng.integers(0, len(y), (E.B, len(y)))
        bs = E.boot(y, p, t, idx); lo, hi = np.percentile(bs, [2.5, 97.5])
        ce = np.mean(f1s(y[src == "coderEval"], P[src == "coderEval"]))
        swf = f1s(y[src == "swe-bench"], P[src == "swe-bench"])
        D = pd.DataFrame(P, index=ids, columns=K).loc[h]
        vA = np.mean(f1s(A.loc[h, K].values, D.values)); vB = np.mean(f1s(Bh.loc[h, K].values, D.values))
        Av = A.loc[h, K].values
        vAB = np.mean([f1_score(Av[agree[:, j], j], D.values[agree[:, j], j], zero_division=0) for j in range(4)])
        L.append(f"| {name} | {np.mean(allf):.3f} | {lo:.3f}–{hi:.3f} | {ce:.3f} | {np.mean(swf):.3f} | {np.mean([swf[0], swf[2], swf[3]]):.3f} | "
                 + "/".join(f"{x:.2f}" for x in allf) + f" | {vA:.3f} | {vB:.3f} | {vAB:.3f} |")
    L.append(f"| reference: human B as detector of human A | | | | | | | {np.mean(f1s(A.loc[h, K].values, Bh.loc[h, K].values)):.3f} | | |")

    L += ["", "## Paired bootstrap on all 301 (2000 resamples, same resamples for both)", "", "| A | B | Δ (A − B) | 95% CI | p (A not better) |", "|---|---|---|---|---|"]
    pairs = [("UniXcoder + SWE pool", "CodeBERT main (pre-declared)"), ("CodeBERT + UniXcoder (both + SWE pool)", "CodeBERT main (pre-declared)"),
             ("CodeBERT + UniXcoder (both + SWE pool)", "UniXcoder + SWE pool"), ("CodeBERT main + UniXcoder + SWE pool", "CodeBERT main (pre-declared)"),
             ("CodeBERT + SWE pool", "CodeBERT main (pre-declared)"), ("CodeBERT main (pre-declared)", "TF-IDF + pool"),
             ("UniXcoder + SWE pool", "TF-IDF + pool + SWE pool")]
    idx = np.random.default_rng(1).integers(0, 301, (E.B, 301))
    for x, z in pairs:
        if x not in res or z not in res:
            continue
        ix, iz = res[x], res[z]
        o = pd.Series(range(len(iz[0])), index=iz[0]).loc[ix[0]].values
        bx = E.boot(ix[2], ix[4], ix[5], idx); bz = E.boot(iz[2][o], iz[4][o], iz[5][o], idx)
        d = bx - bz
        dx = np.mean(f1s(ix[2], ix[3])) - np.mean(f1s(iz[2][o], iz[3][o]))
        L.append(f"| {x} | {z} | {dx:+.3f} | {np.percentile(d, 2.5):+.3f} to {np.percentile(d, 97.5):+.3f} | {np.mean(d <= 0):.3f} |")
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "final_stage1_table.md"), "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("\n".join(L))


if __name__ == "__main__":
    main()
