"""Reviewer question "why not just ask an LLM?": zero-shot LLM detectors vs the fine-tuned CodeBERT detector.

No new API calls; uses labels that already exist for the same 301 prompts:
  * cheap LLMs, plain taxonomy prompt (the paper's four definitions, no decision rules), temperature 0:
      verified_runs/stage1_relabel_pilot/raw/*.jsonl  (gpt-4.1-mini, Gemini Flash, DeepSeek V4.1 Flash)
      + llm_calls.jsonl for tokens and latency
  * frontier chat LLMs with the full frozen v3.2 rules (each one alone, as a single-model detector):
      outputs/stage1_relabel_v3_2/labels_majority.csv  columns <type>@manual:<model>
    NOTE: these three models also MAKE the reference labels, so their score against the majority is optimistic
    (each is one of the three votes). The fair comparison for them is against the two humans.
  * CodeBERT main variant (seed ensemble, out-of-fold, thresholds from validation only) from a combined run folder.
Scored on all 301 against the v3.2 majority (per benchmark too), and on the 100-prompt human check against human A,
human B and the cells where A and B agree.

    python -I experiments/stage1_relabel/llm_baseline_eval.py --runs verified_runs/combined_... \
        --a <human A v3.2 xlsx> --b <human B v3.2 xlsx> [--out verified_runs/llm_baseline]
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
K = ["func", "param", "dep", "ctx"]
MAIN = "codebert+pool+pw+es+soft+freeze+ht+tag+pst"
PILOT = os.path.join(ROOT, "verified_runs", "stage1_relabel_pilot")
CHAT = {"manual:claude-opus-5.5-chat": "Claude Opus 5.5 (chat, full annotation rules)",
        "manual:chatgpt-thinking-chat": "ChatGPT Thinking (chat, full annotation rules)",
        "manual:gemini-chat-high-thinking": "Gemini high-thinking (chat, full annotation rules)"}


def mf(T, P, mask=None):
    out = []
    for j in range(4):
        y, p = T[:, j], P[:, j]
        if mask is not None:
            y, p = y[mask[:, j]], p[mask[:, j]]
        out.append(f1_score(y, p, zero_division=0))
    return float(np.mean(out)), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True); ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "verified_runs", "llm_baseline"))
    a = ap.parse_args()
    import ensemble_eval as E
    from score_human_check_v32 import read

    lab = pd.read_csv(os.path.join(ROOT, "outputs", "stage1_relabel_v3_2", "labels_majority.csv")).set_index("prompt_id")
    Y = pd.read_csv(os.path.join(ROOT, "data", "stage1_labels_v3_2_majority.csv")).set_index("prompt_id")
    src = lab["source"]
    ids = Y.index

    preds = {}
    R = {m: s for (l, m), s in E.collect([a.runs]).items() if l == "new"}
    for m, name in ((MAIN, "CodeBERT detector (ours, main)"), ("unixcoder+pool+pw+es+soft+freeze+ht+tag+pst", "UniXcoder detector (robustness)"),
                    ("tfidf+pool", "TF-IDF + pool"), ("predict every type", "Predict every type")):
        if m in R:
            F, y, p, t = E.ensemble(R[m])
            preds[name] = pd.DataFrame((p >= t).astype(int), index=F["prompt_id"].values, columns=K)
    cost = {}
    calls = [json.loads(l) for l in open(os.path.join(PILOT, "llm_calls.jsonl"), encoding="utf-8")]
    for f in sorted(os.listdir(os.path.join(PILOT, "raw"))):
        rows = [json.loads(l) for l in open(os.path.join(PILOT, "raw", f), encoding="utf-8")]
        ann = rows[0]["annotator"]
        d = {r["prompt_id"]: r["labels"] for r in rows if r.get("labels")}
        name = f"{ann.split(':', 1)[1]} (API, plain prompt)"
        preds[name] = pd.DataFrame([[d[i][k] for k in K] for i in d], index=list(d), columns=K).astype(int)
        prov, mod = ann.split(":", 1)
        c = [x for x in calls if x["provider"] == prov and x["requested_model"] == mod and not x.get("error") and x.get("prompt_tokens")]
        if c:
            cost[name] = (np.mean([x["prompt_tokens"] + x["completion_tokens"] for x in c]), np.median([x["latency_s"] for x in c]),
                          sorted({x["returned_model"] for x in c}))
    for col, name in CHAT.items():
        preds[name] = lab[[f"{k}@{col}" for k in K]].set_axis(K, axis=1).astype(int)

    A, B = read(a.a), read(a.b)
    h = A.index
    agree = A.loc[h, K].values == B.loc[h, K].values

    L = ["# Zero-shot LLM detectors vs the fine-tuned detector (same 301 prompts, no new API calls)", "",
         f"Reference labels: documented annotation rules, 3-model majority. Human check: {len(h)} prompts, two humans with the same rules.",
         "Chat models marked * also produce the reference labels (one of three votes), so their 'vs majority' is optimistic;"
         " compare them on the human columns.", "",
         "| Detector | n | All 301 vs majority | CoderEval | SWE-bench | vs human A | vs human B | vs A=B cells | F/P/D/C vs A=B |",
         "|---|---|---|---|---|---|---|---|---|"]
    for name, P in preds.items():
        common = [i for i in ids if i in P.index]
        T, Pv = Y.loc[common, K].values.astype(int), P.loc[common, K].values
        s = src.loc[common].values
        allm = mf(T, Pv)[0]
        ce = mf(T[s == "coderEval"], Pv[s == "coderEval"])[0]
        sw = mf(T[s == "swe-bench"], Pv[s == "swe-bench"])[0]
        hh = [i for i in h if i in P.index]
        m_ = np.array([list(h).index(i) for i in hh])
        Ph = P.loc[hh, K].values
        vA = mf(A.loc[hh, K].values, Ph)[0]; vB = mf(B.loc[hh, K].values, Ph)[0]
        vAB, per = mf(A.loc[hh, K].values, Ph, agree[m_])
        star = " *" if name in CHAT.values() else ""
        L.append(f"| {name}{star} | {len(common)} | {allm:.3f} | {ce:.3f} | {sw:.3f} | {vA:.3f} | {vB:.3f} | {vAB:.3f} | "
                 + "/".join(f"{x:.2f}" for x in per) + " |")
    T = A.loc[h, K].values
    L.append(f"| reference: human B as a detector of human A | {len(h)} | | | | {mf(T, B.loc[h, K].values)[0]:.3f} | 1.000 | | |")
    L += ["", "## Cost of the API LLM detectors (pilot run, per prompt)", "", "| Model requested | model that answered | mean tokens | median latency (s) |", "|---|---|---|---|"]
    for name, (tok, lat, ret) in cost.items():
        L.append(f"| {name} | {', '.join(ret)} | {tok:.0f} | {lat:.1f} |")
    L += ["", "The CodeBERT detector runs locally (125M parameters, one forward pass per prompt), with no API cost and no data leaving the machine."]
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "llm_baseline.md"), "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("\n".join(L))


if __name__ == "__main__":
    main()
