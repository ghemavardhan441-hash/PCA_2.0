"""Score the filled human-check sheets against each other and against the v3.1 model labels.

    python experiments/stage1_relabel/score_human_check.py \
        --a path/to/human_check_annotator_A.xlsx --b path/to/human_check_annotator_B.xlsx

Reports, per ambiguity type and for CoderEval / SWE-bench separately:
  - human A vs human B (Cohen kappa, % agreement)        -> how subjective the task is for people
  - each human vs the 3-model majority vote              -> are the model labels as good as a person?
  - human consensus (items where A == B) vs majority     -> accuracy of the model vote on clear items
  - each human vs each single model
Writes outputs/stage1_relabel_v3_1/human_check/report.md and scores.json.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HERE = os.path.dirname(os.path.abspath(__file__))
V31 = os.path.join(ROOT, "outputs", "stage1_relabel_v3_1")
TYPES = ["func", "param", "dep", "ctx"]
MODELS = {"manual:claude-opus-5.5-chat": "Opus", "manual:gemini-chat-high-thinking": "Gemini",
          "manual:chatgpt-thinking-chat": "ChatGPT-T"}


def kappa(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def read_sheet(path, who):
    df = pd.read_excel(path, sheet_name="labels")
    df.columns = [c.split(" ")[0] for c in df.columns]
    bad = []
    for t in TYPES:
        v = pd.to_numeric(df[t], errors="coerce")
        for item in df.loc[~v.isin([0, 1]), "item"]:
            bad.append(f"{item}:{t}")
        df[t] = v
    if bad:
        sys.exit(f"Annotator {who}: {len(bad)} cells are blank or not 0/1, e.g. {bad[:10]}. Fill them and rerun.")
    return df[["item"] + TYPES].rename(columns={t: f"{t}@{who}" for t in TYPES})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", default=os.path.join(V31, "human_check"))
    a = ap.parse_args()
    imap = pd.read_csv(os.path.join(HERE, "claude_chat", "validation_item_map.csv"))
    lab = pd.read_csv(os.path.join(V31, "labels_majority.csv"))
    D = imap.merge(lab, on=["prompt_id", "source"]).merge(read_sheet(a.a, "A"), on="item").merge(read_sheet(a.b, "B"), on="item")
    assert len(D) == 50, f"expected 50 items, got {len(D)}"
    for s in MODELS:
        assert f"func@{s}" in D, f"model labels missing for {s}; rebuild the v3.1 report with these annotators"

    res, L = {}, ["# Human check of the v3.1 labels (50 validation prompts)", ""]
    for scope, x in [("all", D)] + list(D.groupby("source")):
        r = {}
        for t in TYPES:
            A, B, M = x[f"{t}@A"], x[f"{t}@B"], x[t]
            agree = A == B
            r[t] = {"n": len(x), "prev_A": round(A.mean(), 2), "prev_B": round(B.mean(), 2), "prev_majority": round(M.mean(), 2),
                    "A_vs_B": round(kappa(A, B), 3), "A_vs_B_pct": round(agree.mean(), 3),
                    "A_vs_majority": round(kappa(A, M), 3), "B_vs_majority": round(kappa(B, M), 3),
                    "consensus_items": int(agree.sum()),
                    "majority_correct_on_consensus": round(float((M[agree] == A[agree]).mean()), 3) if agree.any() else None}
            for s, n in MODELS.items():
                r[t][f"A_vs_{n}"] = round(kappa(A, x[f"{t}@{s}"]), 3)
                r[t][f"B_vs_{n}"] = round(kappa(B, x[f"{t}@{s}"]), 3)
        res[scope] = r
        L += [f"## {scope} ({len(x)} prompts)", "",
              "| | Functional | Parametric | Dependency | Contextual |", "|---|---|---|---|---|"]
        rows = [("Human A vs human B (κ)", "A_vs_B"), ("Human A vs human B (% same)", "A_vs_B_pct"),
                ("Human A vs model majority (κ)", "A_vs_majority"), ("Human B vs model majority (κ)", "B_vs_majority"),
                ("Majority correct where A and B agree", "majority_correct_on_consensus"),
                ("Positive rate A / B / majority", None)]
        for name, key in rows:
            if key:
                L.append(f"| {name} | " + " | ".join(str(r[t][key]) for t in TYPES) + " |")
            else:
                L.append(f"| {name} | " + " | ".join(f"{r[t]['prev_A']} / {r[t]['prev_B']} / {r[t]['prev_majority']}" for t in TYPES) + " |")
        L += ["", "Each human vs each model (κ):", ""]
        for n in MODELS.values():
            L.append(f"- {n}: A " + ", ".join(f"{t} {r[t][f'A_vs_{n}']}" for t in TYPES)
                     + "; B " + ", ".join(f"{t} {r[t][f'B_vs_{n}']}" for t in TYPES))
        L.append("")
    L += ["How to read it: if 'human vs model majority' is about as high as 'human A vs human B', the model "
          "labels are as reliable as a second person and can be used. If the humans agree with each other much "
          "more than with the models, the model labels are not good enough for that type."]
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "scores.json"), "w"), indent=1)
    open(os.path.join(a.out, "report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
