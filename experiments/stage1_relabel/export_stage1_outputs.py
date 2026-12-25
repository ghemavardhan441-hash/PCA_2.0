"""Export leak-free Stage 1 outputs for Stages 2-6.

For every CoderEval row of annotations_LABELED.xlsx (the rows Stages 2-6 iterate over; one row per generator LLM and
function), write the main detector's OUT-OF-FOLD probabilities and thresholds: each prompt gets the prediction of the CV
models that never saw it (seed ensemble, thresholds tuned on that fold's validation part). Also written: the v3.2
majority labels (= the "oracle" condition for the end-to-end ablation) and a prompt-level file for all 301 prompts.

    python -I experiments/stage1_relabel/export_stage1_outputs.py --runs verified_runs/param_swepool \
        --benchmark path/to/CoderEval4Python.json
Writes data/stage1_v32_detector_oof_prompts.csv, data/stage1_v32_detector_oof_codereval_rows.csv (+ .sha256)
and verified_runs/final_stage1/stage1_outputs.md
"""
import argparse, hashlib, json, os, re, sys
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import ensemble_eval as E

K = E.K
MAIN = "unixcoder+pool+swepool+pw+es+soft+freeze+ht+tag+pst"


def norm(t):
    return re.sub(r"\s+", " ", str(t)).strip()


def sha(t):
    return hashlib.sha256(t.encode("utf-8")).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--benchmark", required=True)
    ap.add_argument("--method", default=MAIN)
    a = ap.parse_args()
    R = {m: s for (l, m), s in E.collect(a.runs).items() if l == "new"}
    F, y, p, t = E.ensemble(R[a.method])
    P = F.copy()
    for j, k in enumerate(K):
        P[f"p_{k}"] = p[:, j].round(6); P[f"t_{k}"] = t[:, j].round(4); P[f"det_{k}"] = (p[:, j] >= t[:, j]).astype(int)
        P[f"oracle_{k}"] = y[:, j]
    P["n_detected"] = P[[f"det_{k}" for k in K]].sum(1)
    P.insert(2, "detector", a.method)

    ce = {r["_id"]: r for r in json.load(open(a.benchmark, encoding="utf-8"))["RECORDS"]}
    d = pd.read_excel(os.path.join(ROOT, "data", "annotations_LABELED.xlsx"))
    d["row"] = d.index
    c = d[d.source_dataset == "coderEval"].copy()
    c["sample_id"] = c.sample_id.astype(str)
    c["llm"] = c.source_folder.str.split("-").str[0]
    c["prompt_id"] = c.prompt.fillna("").map(lambda s: sha(norm(s)))
    c["in_benchmark"] = c.sample_id.isin(ce)
    rows = c[["row", "llm", "sample_id", "project", "name", "prompt_id", "in_benchmark"]].merge(
        P.drop(columns=["source"]), on="prompt_id", how="left", validate="many_to_one")
    assert rows["p_func"].notna().all(), "a CoderEval row has no out-of-fold prediction"
    rows["level"] = rows.sample_id.map(lambda s: ce[s]["level"] if s in ce else "")

    d_ = os.path.join(ROOT, "data")
    fp, fr = "stage1_v32_detector_oof_prompts.csv", "stage1_v32_detector_oof_codereval_rows.csv"
    P.to_csv(os.path.join(d_, fp), index=False); rows.to_csv(os.path.join(d_, fr), index=False)
    with open(os.path.join(d_, "stage1_v32_detector_oof.sha256"), "w", newline="\n") as f:
        for fn in (fp, fr):
            f.write(hashlib.sha256(open(os.path.join(d_, fn), "rb").read()).hexdigest() + "  " + fn + "\n")

    u = rows.drop_duplicates("sample_id")
    L = ["# Stage 1 outputs for Stages 2-6 (leak-free, out-of-fold)", "",
         f"Detector: `{a.method}`, seed ensemble, out-of-fold predictions from grouped 5-fold CV; thresholds tuned on validation folds only.",
         "",
         f"- CoderEval rows in annotations_LABELED.xlsx: {len(rows)} (per generator: {rows.llm.value_counts().to_dict()}), "
         f"{rows.sample_id.nunique()} functions, {rows.prompt_id.nunique()} distinct prompts; every row has an out-of-fold prediction.",
         f"- CoderEval4Python.json has {len(ce)} functions; {len(ce) - rows.sample_id.nunique()} of them have no annotated prompt and are not covered"
         " (the submitted Stages 5-6 skip them too).", ""]
    Y, D = rows[[f"oracle_{k}" for k in K]].values, rows[[f"det_{k}" for k in K]].values
    L += ["| Over the CoderEval rows | Functional | Parametric | Dependency | Contextual |", "|---|---|---|---|---|",
          "| detected (share of rows) | " + " | ".join(f"{x:.2f}" for x in D.mean(0)) + " |",
          "| oracle v3.2 label (share) | " + " | ".join(f"{x:.2f}" for x in Y.mean(0)) + " |",
          "| detector recall vs oracle | " + " | ".join(f"{(D[:, j] & Y[:, j]).sum() / max(Y[:, j].sum(), 1):.2f}" for j in range(4)) + " |",
          "| detector precision vs oracle | " + " | ".join(f"{(D[:, j] & Y[:, j]).sum() / max(D[:, j].sum(), 1):.2f}" for j in range(4)) + " |",
          "| F1 vs oracle | " + " | ".join(f"{f1_score(Y[:, j], D[:, j], zero_division=0):.2f}" for j in range(4)) + " |", "",
          f"Rows with no detected type: {(rows.n_detected == 0).mean():.1%} (oracle: {(Y.sum(1) == 0).mean():.1%}).",
          f"Mean types per row: detector {rows.n_detected.mean():.2f}, oracle {Y.sum(1).mean():.2f}."]
    o = os.path.join(ROOT, "verified_runs", "final_stage1"); os.makedirs(o, exist_ok=True)
    open(os.path.join(o, "stage1_outputs.md"), "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
