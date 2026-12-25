"""Score the returned v3.2 human-check sheets (make_human_check_v32.py).

    python experiments/stage1_relabel/score_human_check_v32.py --a A.xlsx --b B.xlsx [--runs DIR]

Reports, for all 100 / CoderEval 64 / SWE-bench 36:
  * Cohen kappa human A vs human B, per type, and macro-F1 of one human against the other
  * each human vs the v3.2 three-model majority (the test labels): kappa and macro-F1
  * with --runs (a folder of oof_*.csv): the detector seed ensembles scored against A, B and A=B cells
Copies the two sheets to verified_runs/human_check_v32/ and writes FINDINGS.md there.
"""
import argparse, os, shutil, sys
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HERE = os.path.dirname(os.path.abspath(__file__))
K = ["func", "param", "dep", "ctx"]
MAP = os.path.join(ROOT, "outputs", "stage1_relabel_v3_2", "human_check_v32", "item_map_DO_NOT_SEND.csv")


def kappa(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float("nan") if pe == 1 else ((a == b).mean() - pe) / (1 - pe)


def read(path):
    d = pd.read_excel(path, sheet_name="labels")
    d.columns = ["item", "prompt"] + K + ["why"][: len(d.columns) - 6]
    bad = d[K].isna().any(axis=1) | ~d[K].isin([0, 1]).all(axis=1)
    if bad.any():
        sys.exit(f"{os.path.basename(path)}: {int(bad.sum())} rows with blank or non-0/1 labels, e.g. {d.loc[bad, 'item'].head(5).tolist()}")
    m = pd.read_csv(MAP)
    assert len(d) == 100 and (d["item"].values == m["item"].values).all(), "item order differs from the map"
    return d.assign(prompt_id=m.prompt_id.values, source=m.source.values).set_index("prompt_id")[["source"] + K].astype({k: int for k in K})


def mf(t, p):
    f = [f1_score(t[:, j], p[:, j], zero_division=0) for j in range(4)]
    return float(np.mean(f)), f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True); ap.add_argument("--runs", default=None)
    a = ap.parse_args()
    A, B = read(a.a), read(a.b)
    Y = pd.read_csv(os.path.join(ROOT, "data", "stage1_labels_v3_2_majority.csv")).set_index("prompt_id").loc[A.index, K].astype(int)
    out = os.path.join(ROOT, "verified_runs", "human_check_v32"); os.makedirs(out, exist_ok=True)
    for src, n in ((a.a, "human_A_v32_sheet_100.xlsx"), (a.b, "human_B_v32_sheet_100.xlsx")):
        shutil.copy(src, os.path.join(out, n))
    L = ["# Second human check: two new annotators with the frozen v3.2 rules (100 prompts)", ""]
    for scope in ("all", "coderEval", "swe-bench"):
        m = np.ones(len(A), bool) if scope == "all" else (A["source"].values == scope)
        a_, b_, y_ = A[K].values[m], B[K].values[m], Y.values[m]
        L += [f"## {scope} (n = {m.sum()})", "", "| | F | P | D | C | mean κ | macro-F1 |", "|---|---|---|---|---|---|---|"]
        for name, x, z in (("A vs B", a_, b_), ("A vs model majority", a_, y_), ("B vs model majority", b_, y_)):
            ks = [kappa(x[:, j], z[:, j]) for j in range(4)]
            L.append(f"| {name} | " + " | ".join(f"{k:.2f}" for k in ks) + f" | {np.nanmean(ks):.2f} | {mf(z, x)[0]:.3f} |")
        L.append(f"| positives A / B / majority | " + " | ".join(f"{a_[:, j].sum()}/{b_[:, j].sum()}/{y_[:, j].sum()}" for j in range(4)) + " | | |")
        L.append("")
    if a.runs:
        sys.path.insert(0, HERE)
        import ensemble_eval as E
        R = {m_: s for (l, m_), s in E.collect([a.runs]).items() if l == "new"}
        agree = A[K].values == B[K].values
        L += ["## Detector (seed ensemble) against the new humans", "",
              "| Method | vs majority | vs A | vs B | vs A=B cells | SWE-bench vs A=B |", "|---|---|---|---|---|---|"]
        swe = A["source"].values == "swe-bench"
        for meth in sorted(R):
            if len(R[meth]) < 2:
                continue
            F, y, p, t = E.ensemble(R[meth]); Pd = pd.DataFrame((p >= t).astype(int), index=F["prompt_id"], columns=K).loc[A.index].values
            def onmask(T, mask):
                return np.mean([f1_score(T[mask[:, j], j], Pd[mask[:, j], j], zero_division=0) for j in range(4)])
            ag_sw = agree & swe[:, None]
            L.append(f"| {meth} | {mf(Y.values, Pd)[0]:.3f} | {mf(A[K].values, Pd)[0]:.3f} | {mf(B[K].values, Pd)[0]:.3f} | "
                     f"{onmask(A[K].values, agree):.3f} | {onmask(A[K].values, ag_sw):.3f} |")
        L.append("")
    open(os.path.join(out, "FINDINGS.md"), "w", encoding="utf-8").write("\n".join(L))
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("\n".join(L))


if __name__ == "__main__":
    main()
