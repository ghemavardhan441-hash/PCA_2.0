"""Compare model labels with the two human annotators (labels on the v1 audit sheets, 100 prompts).

    python experiments/stage1_relabel/compare_with_humans.py --run outputs/stage1_relabel_v3_2

--run is a folder written by relabel_prompt_only.py (labels_majority.csv with per-annotator columns).
Prints, per type and per benchmark: human A vs B, each human vs the model majority, each human vs each
model, the models' Fleiss kappa, and positive rates. Writes <run>/human_comparison.md and .json.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HUM = os.path.join(ROOT, "verified_runs", "human_check_v1_sheets")
K = ["func", "param", "dep", "ctx"]
COLS = dict(zip(["Functional", "Parametric", "Dependency", "Contextual"], K))


def kappa(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float("nan") if pe == 1 else ((a == b).mean() - pe) / (1 - pe)


def fleiss(M):
    M = np.asarray(M, int)
    n = M.shape[1]
    p1 = M.sum(1)
    Pb = ((p1 * (p1 - 1) + (n - p1) * (n - p1 - 1)) / (n * (n - 1))).mean()
    pj = M.mean()
    Pe = pj ** 2 + (1 - pj) ** 2
    return float("nan") if Pe == 1 else (Pb - Pe) / (1 - Pe)


def human(who):
    f = os.path.join(HUM, f"human_{who}_v1_sheet_100.xlsx")
    d = pd.read_excel(f, sheet_name="labels").rename(columns=COLS)
    return d[["prompt_id"] + K].rename(columns={k: f"{k}@{who}" for k in K})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    lab = pd.read_csv(os.path.join(a.run, "labels_majority.csv"))
    models = sorted({c.split("@", 1)[1] for c in lab.columns if "@" in c})
    D = lab.merge(human("A"), on="prompt_id").merge(human("B"), on="prompt_id")
    short = {m: m.split(":", 1)[1] for m in models}
    out, L = {}, [f"# Models vs humans: {os.path.basename(os.path.abspath(a.run))}", "",
                  f"Models: {', '.join(short.values())}. Prompts with human labels: {len(D)}.", ""]
    for scope, x in [("all", D)] + list(D.groupby("source")):
        r = {k: {"A_vs_B": kappa(x[f"{k}@A"], x[f"{k}@B"]),
                 "A_vs_majority": kappa(x[f"{k}@A"], x[k]), "B_vs_majority": kappa(x[f"{k}@B"], x[k]),
                 "models_fleiss": fleiss(x[[f"{k}@{m}" for m in models]]),
                 "rate_A": x[f"{k}@A"].mean(), "rate_B": x[f"{k}@B"].mean(), "rate_majority": x[k].mean(),
                 **{f"humans_vs_{short[m]}": (kappa(x[f"{k}@A"], x[f"{k}@{m}"]) + kappa(x[f"{k}@B"], x[f"{k}@{m}"])) / 2
                    for m in models}} for k in K}
        out[scope] = {k: {q: round(float(v), 3) for q, v in d.items()} for k, d in r.items()}
        L += [f"## {scope} ({len(x)} prompts)", "", "| | Func | Param | Dep | Ctx | Mean |", "|---|---|---|---|---|---|"]
        rows = [("Human A vs human B", "A_vs_B"), ("Human A vs model majority", "A_vs_majority"),
                ("Human B vs model majority", "B_vs_majority"), ("Models among themselves (Fleiss)", "models_fleiss")]
        rows += [(f"Humans (avg) vs {short[m]}", f"humans_vs_{short[m]}") for m in models]
        for name, key in rows:
            v = [r[k][key] for k in K]
            L.append(f"| {name} | " + " | ".join(f"{z:.2f}" for z in v) + f" | {np.nanmean(v):.2f} |")
        L.append("| Positive rate A / B / majority | " + " | ".join(
            f"{r[k]['rate_A']:.2f} / {r[k]['rate_B']:.2f} / {r[k]['rate_majority']:.2f}" for k in K) + " | |")
        L.append("")
    L.append("Read: if 'human vs model majority' is close to 'human A vs human B', the model labels are as good as a second person.")
    open(os.path.join(a.run, "human_comparison.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(a.run, "human_comparison.json"), "w"), indent=1)
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
