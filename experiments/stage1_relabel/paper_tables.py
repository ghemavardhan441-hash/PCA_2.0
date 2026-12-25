"""Paper tables for Stage 1 (ambiguity detection). Writes verified_runs/final_stage1/paper_tables.md.

Table 1  main comparison: our detector vs baselines and zero-shot LLM detectors (all on the same 301 real prompts).
Table 2  ablation: what each ingredient adds (backbone, training data, training tricks).
Table 3  per-type F1 of the main detector next to the strongest baselines.
Detectors: seed ensemble (3 seeds) of out-of-fold predictions from grouped 5-fold CV by task; every threshold is tuned on
validation folds only. LLM detectors: existing temperature-0 labels from the plain-taxonomy prompt (no training, no API
calls made here). Frontier chat LLMs with the full v3.2 rules are left out of Table 1 because they produce the reference
labels; they are reported against the humans in llm_baseline.md as an upper bound.

    python -I experiments/stage1_relabel/paper_tables.py --runs verified_runs/param_swepool \
        verified_runs/combined_20261224_193914_with_unixcoder --a <human A xlsx> --b <human B xlsx>
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import ensemble_eval as E
from score_human_check_v32 import read

K = E.K
TR = "+pw+es+soft+freeze+ht+tag+pst"
MAIN = "unixcoder+pool+swepool" + TR
PILOT = os.path.join(ROOT, "verified_runs", "stage1_relabel_pilot", "raw")


def f1s(y, P):
    return [f1_score(y[:, j], P[:, j], zero_division=0) for j in range(4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "verified_runs", "final_stage1"))
    a = ap.parse_args()
    R = {m: s for (l, m), s in E.collect(a.runs).items() if l == "new"}
    Y = pd.read_csv(os.path.join(ROOT, "data", "stage1_labels_v3_2_majority.csv")).set_index("prompt_id")
    ids = Y.index.values
    src = pd.read_csv(os.path.join(ROOT, "outputs", "stage1_relabel_v3_2", "labels_majority.csv")).set_index("prompt_id").loc[ids, "source"].values
    y = Y.loc[ids, K].values.astype(int)

    def det(m):
        F, _, p, t = E.ensemble(R[m]); o = pd.Series(range(len(F)), index=F["prompt_id"].values).loc[ids].values
        return p[o], t[o]

    def hard(P):
        return P.astype(float), np.full(P.shape, 0.5)

    def llm(fname):
        d = {}
        for l in open(os.path.join(PILOT, fname), encoding="utf-8"):
            r = json.loads(l)
            if r.get("labels"):
                d[r["prompt_id"]] = [r["labels"][k] for k in K]
        P = np.array([d.get(i, [0, 0, 0, 0]) for i in ids]); miss = sum(i not in d for i in ids)
        return hard(P), miss

    A, Bh = read(a.a), read(a.b)
    h = A.index; hi_ = pd.Series(range(len(ids)), index=ids).loc[h].values
    agree = A.loc[h, K].values == Bh.loc[h, K].values
    idx = np.random.default_rng(0).integers(0, len(ids), (E.B, len(ids)))

    def row(name, p, t, note=""):
        P = (p >= t).astype(int)
        al = f1s(y, P); bs = E.boot(y, p, t, idx); lo, hi = np.percentile(bs, [2.5, 97.5])
        ce = np.mean(f1s(y[src == "coderEval"], P[src == "coderEval"])); sw = f1s(y[src == "swe-bench"], P[src == "swe-bench"])
        Ph = P[hi_]; Av = A.loc[h, K].values
        vA = np.mean(f1s(Av, Ph)); vB = np.mean(f1s(Bh.loc[h, K].values, Ph))
        vAB = np.mean([f1_score(Av[agree[:, j], j], Ph[agree[:, j], j], zero_division=0) for j in range(4)])
        return dict(name=name + note, all=np.mean(al), ci=f"{lo:.3f}–{hi:.3f}", ce=ce, sw=np.mean(sw), sw3=np.mean([sw[0], sw[2], sw[3]]),
                    per=al, vA=vA, vB=vB, vAB=vAB, boot=bs)

    rows = {}
    rows["main"] = row("**Ours: UniXcoder detector (+ pools, + training refinements)**", *det(MAIN))
    rows["cb"] = row("CodeBERT detector, same recipe without SWE pool (submitted backbone)", *det("codebert+pool" + TR))
    rows["fuse"] = None
    rows["tfidf"] = row("TF-IDF + logistic regression (+ same pools)", *det("tfidf+pool+swepool"))
    rows["src"] = row("Benchmark-only baseline (source → type rates)", *det("source"))
    rows["all"] = row("Predict every type", *det("predict every type"))
    for key, f, nm in (("ds", "sarvam_deepseekv4.1-flash-1214.jsonl", "DeepSeek V4.1 Flash, zero-shot"),
                       ("gpt", "openai_gpt-4.1-mini.jsonl", "GPT-4.1-mini, zero-shot"),
                       ("gem", "gemini_gemini-2.5-flash.jsonl", "Gemini Flash (served as 3.5-flash-lite), zero-shot")):
        (p, t), miss = llm(f)
        rows[key] = row(nm, p, t, f" (14 failed calls counted as 'no type')" if miss else "")
    # fusion of CodeBERT main and UniXcoder main, thresholds tuned on averaged validation probabilities
    parts = [E.fuse_seed(R["codebert+pool" + TR][s], R[MAIN][s], True) for s in sorted(R[MAIN])]
    al = [pd.DataFrame(np.hstack([q[2], q[3]]), index=q[0]["prompt_id"].values).loc[ids].values for q in parts]
    rows["fuse"] = row("CodeBERT + UniXcoder fusion", np.mean([x[:, :4] for x in al], 0), np.mean([x[:, 4:] for x in al], 0))

    def ptest(x, z):
        d = rows[x]["boot"] - rows[z]["boot"]
        return f"{rows[x]['all'] - rows[z]['all']:+.3f} ({np.percentile(d, 2.5):+.3f} to {np.percentile(d, 97.5):+.3f}), p = {np.mean(d <= 0):.3f}"

    hum = np.mean(f1s(A.loc[h, K].values, Bh.loc[h, K].values))
    L = ["# Stage 1 paper tables (ambiguity detection)", "",
         "All numbers: 301 real prompts (192 CoderEval, 109 SWE-bench), labels = majority of three LLM annotators under the documented"
         " annotation rules, macro-F1 over the four types. Trained detectors: grouped 5-fold CV by task, 3 seeds averaged, thresholds"
         " from validation folds only. 95% CI: 2,000 bootstrap resamples of the 301 prompts. Human columns: 100-prompt check"
         " labelled independently by two annotators with the same rules.", "",
         "## Table 1. Detector comparison", "",
         "| Detector | Macro-F1 (all 301) | 95% CI | CoderEval | SWE-bench | SWE-bench, 3 types† | vs human A | vs human B | vs cells A = B |",
         "|---|---|---|---|---|---|---|---|---|"]
    order = ["main", "fuse", "cb", "tfidf", "ds", "gpt", "gem", "src", "all"]
    for kk in order:
        r = rows[kk]
        L.append(f"| {r['name']} | {r['all']:.3f} | {r['ci']} | {r['ce']:.3f} | {r['sw']:.3f} | {r['sw3']:.3f} | {r['vA']:.3f} | {r['vB']:.3f} | {r['vAB']:.3f} |")
    L.append(f"| *Human B as a detector of human A (agreement ceiling)* | | | | | | *{hum:.3f}* | | |")
    L += ["", "† Functional, Dependency, Contextual; Parametric is left out because SWE-bench has only 3 positive prompts (it is kept in every other column).", "",
          "Paired bootstrap, ours minus other (Δ macro-F1 on all 301, 95% CI, one-sided p):", ""]
    for z, nm in (("cb", "CodeBERT detector"), ("fuse", "CodeBERT + UniXcoder fusion"), ("tfidf", "TF-IDF"), ("ds", "DeepSeek V4.1 Flash zero-shot"),
                  ("gpt", "GPT-4.1-mini zero-shot"), ("all", "Predict every type")):
        L.append(f"- vs {nm}: {ptest('main', z)}")

    abl = [("TF-IDF + logistic regression", "tfidf"), ("CodeBERT, 301 prompts only", "codebert"), ("+ 530 synthetic prompts", "codebert+synth"),
           ("+ 1,090 real CoderEval pool prompts (instead of synthetic)", "codebert+pool"), ("+ class weights, early stopping", "codebert+pool+pw+es"),
           ("+ soft labels, partial freezing, head+tail input, benchmark tag, per-benchmark thresholds", "codebert+pool" + TR),
           ("+ 724 SWE-bench (Django) pool issues", "codebert+pool+swepool" + TR),
           ("UniXcoder backbone, same recipe without SWE pool", "unixcoder+pool" + TR), ("**UniXcoder backbone + SWE pool (ours)**", MAIN)]
    L += ["", "## Table 2. Ablation (trained detectors, same CV folds)", "",
          "| Configuration | Macro-F1 (all) | CoderEval | SWE-bench | SWE-bench, 3 types | F1 F / P / D / C |", "|---|---|---|---|---|---|"]
    for nm, m in abl:
        if m not in R:
            continue
        r = row(nm, *det(m))
        L.append(f"| {nm} | {r['all']:.3f} | {r['ce']:.3f} | {r['sw']:.3f} | {r['sw3']:.3f} | " + " / ".join(f"{x:.2f}" for x in r["per"]) + " |")

    L += ["", "## Table 3. Per-type F1 (all 301) and label prevalence", "",
          "| Type | Positives (CoderEval / SWE-bench) | Ours | CodeBERT | TF-IDF | DeepSeek zero-shot | Predict every type |", "|---|---|---|---|---|---|---|"]
    names = {"func": "Functional", "param": "Parametric", "dep": "Dependency", "ctx": "Contextual"}
    for j, k in enumerate(K):
        pc = f"{y[src == 'coderEval', j].sum()} / {y[src == 'swe-bench', j].sum()}"
        L.append(f"| {names[k]} | {pc} | " + " | ".join(f"{rows[x]['per'][j]:.2f}" for x in ("main", "cb", "tfidf", "ds", "all")) + " |")
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "paper_tables.md"), "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("\n".join(L))


if __name__ == "__main__":
    main()
