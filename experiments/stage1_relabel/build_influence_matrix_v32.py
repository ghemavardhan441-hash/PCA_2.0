"""Rebuild the Stage 1 influence matrix I(t -> t') from the frozen v3.2 labels (leak-free).

Same formula as the submitted pipeline (stage1_priority_ranking.py):
    I(i -> j) = max(0, P(j = 1 | i = 1) - P(j = 1 | i = 0)),  I(i -> i) = 0,  normalised by its maximum.
Old version: learned on a random 70% of annotations_LABELED.xlsx (old labels, rows of the same task in train and test).
New version (main): learned only on the 1,090 real CoderEval pool prompts, which are training-only, never among the 301
evaluation prompts, and come from the same benchmark as the end-to-end evaluation. Two alternatives are written for a
robustness check: (b) CoderEval pool + SWE-bench pool, (c) the 192 CoderEval evaluation prompts (NOT leak-free; shown only
to check that the pool matrix matches the evaluation distribution).

    python -I experiments/stage1_relabel/build_influence_matrix_v32.py [--old <old influence_matrix.npy>]
Writes data/stage1_influence_matrix_v3_2.npy (+ _norm.npy, .csv, .sha256) and verified_runs/final_stage1/influence_matrix.md
"""
import argparse, hashlib, os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
K = ["func", "param", "dep", "ctx"]
NAMES = ["Functional", "Parametric", "Dependency", "Contextual"]


def influence(L):
    M = np.zeros((4, 4))
    for i in range(4):
        for j in range(4):
            if i == j:
                continue
            a, b = L[:, i] == 1, L[:, i] == 0
            pj_i = L[a, j].mean() if a.any() else 0.0
            pj_ni = L[b, j].mean() if b.any() else 0.0
            M[i, j] = max(0.0, pj_i - pj_ni)
    return M


def table(M, title):
    out = [f"**{title}**", "", "| resolved ↓ / influenced → | " + " | ".join(NAMES) + " |", "|---|---|---|---|---|"]
    for i in range(4):
        out.append(f"| {NAMES[i]} | " + " | ".join(f"{M[i, j]:.3f}" for j in range(4)) + " |")
    return out + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default=None)
    a = ap.parse_args()
    pool = pd.read_csv(os.path.join(ROOT, "data", "stage1_realpool_labels_v3_2.csv"))
    swe = pd.read_csv(os.path.join(ROOT, "data", "stage1_swepool_labels_v3_2.csv"))
    ev = pd.read_csv(os.path.join(ROOT, "data", "stage1_labels_v3_2_majority.csv"))
    ce_eval = ev[ev["source"] == "coderEval"]
    sets = {"main: CoderEval pool (training-only)": pool[K].values.astype(int),
            "alt: CoderEval pool + SWE-bench pool": np.vstack([pool[K].values, swe[K].values]).astype(int),
            "check: 192 CoderEval evaluation prompts (not leak-free)": ce_eval[K].values.astype(int)}
    L = ["# Influence matrix I(t → t′) rebuilt from the v3.2 labels", "",
         "Formula unchanged from the submitted pipeline: I(i→j) = max(0, P(j|i) − P(j|¬i)); diagonal 0; the normalised"
         " version (divided by its maximum) is what Stage 2's cascade uses.", ""]
    mats = {}
    for name, X in sets.items():
        M = influence(X); mats[name] = M
        L += table(M, f"{name} — n = {len(X)}, positive rate F/P/D/C = " + "/".join(f"{x:.2f}" for x in X.mean(0)))
    main_M = mats["main: CoderEval pool (training-only)"]
    if a.old and os.path.exists(a.old):
        old = np.load(a.old); L += table(old, "old matrix (submitted, old labels)")
    norm = main_M / main_M.max() if main_M.max() > 0 else main_M
    L += table(norm, "main, normalised (the one Stage 2 loads)")
    chk = mats["check: 192 CoderEval evaluation prompts (not leak-free)"]
    L += [f"Mean absolute difference, main vs evaluation-prompt matrix: {np.abs(main_M - chk).mean():.3f};"
          f" vs CoderEval+SWE pool: {np.abs(main_M - mats['alt: CoderEval pool + SWE-bench pool']).mean():.3f}."]
    d = os.path.join(ROOT, "data")
    np.save(os.path.join(d, "stage1_influence_matrix_v3_2.npy"), main_M)
    np.save(os.path.join(d, "stage1_influence_matrix_v3_2_norm.npy"), norm)
    pd.DataFrame(norm, index=NAMES, columns=NAMES).to_csv(os.path.join(d, "stage1_influence_matrix_v3_2_norm.csv"), float_format="%.6f")
    with open(os.path.join(d, "stage1_influence_matrix_v3_2.sha256"), "w", newline="\n") as f:
        for fn in ("stage1_influence_matrix_v3_2.npy", "stage1_influence_matrix_v3_2_norm.npy", "stage1_influence_matrix_v3_2_norm.csv"):
            f.write(hashlib.sha256(open(os.path.join(d, fn), "rb").read()).hexdigest() + "  " + fn + "\n")
    o = os.path.join(ROOT, "verified_runs", "final_stage1"); os.makedirs(o, exist_ok=True)
    open(os.path.join(o, "influence_matrix.md"), "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    import sys; sys.stdout.reconfigure(encoding="utf-8", errors="replace"); print("\n".join(L))


if __name__ == "__main__":
    main()
