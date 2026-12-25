"""Majority vote and agreement for the 99 cross-repo SWE-bench Parametric candidates (v3.2 rules, 3 chat annotators).

Reads outputs/stage1_relabel_v3_2_swexrepo/raw/manual_*.jsonl (written by import_chat_labels.py --out ...swepool),
keeps issues labelled by all three, and writes
  data/stage1_swexrepo_labels_v3_2.csv (+ .sha256)    prompt_id, func, param, dep, ctx, n_annotators
  data/stage1_swexrepo_votes.csv (+ .sha256)          prompt_id, set, v_func, v_param, v_dep, v_ctx (votes 0-3, for '+soft')
  outputs/stage1_relabel_v3_2_swexrepo/agreement.md   Fleiss / pairwise Cohen kappa, prevalence vs the SWE-bench-109
Safe to rerun after each new batch (the label file then only holds the prompts labelled so far).
"""
import hashlib, json, os, sys
from itertools import combinations
import numpy as np, pandas as pd
from synth_majority import cohen, fleiss, K, T, ANN

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "outputs", "stage1_relabel_v3_2_swexrepo")


def main():
    lab = {}
    for a in ANN:
        fn = os.path.join(OUT, "raw", a.replace(":", "_") + ".jsonl")
        lab[a] = {r["prompt_id"]: r["labels"] for r in map(json.loads, open(fn, encoding="utf-8")) if r.get("labels")} \
            if os.path.exists(fn) else {}
    pool = pd.read_csv(os.path.join(ROOT, "data", "stage1_swexrepo_prompts.csv"))
    ids = sorted(set.intersection(*(set(d) for d in lab.values())) & set(pool["prompt_id"]))
    print({a: len(d) for a, d in lab.items()}, "-> labelled by all 3:", len(ids), "of", len(pool))
    if not ids:
        return
    V = {a: np.array([[lab[a][i][k] for k in K] for i in ids]) for a in ANN}
    maj = (sum(V.values()) >= 2).astype(int)
    out = pd.DataFrame(maj, columns=K); out.insert(0, "prompt_id", ids); out["n_annotators"] = 3
    fn = os.path.join(ROOT, "data", "stage1_swexrepo_labels_v3_2.csv")
    out.to_csv(fn, index=False, lineterminator="\n")
    open(fn + ".sha256", "w").write(hashlib.sha256(open(fn, "rb").read()).hexdigest() + "  " + os.path.basename(fn) + "\n")
    votes = pd.DataFrame(sum(V.values()), columns=[f"v_{k}" for k in K]); votes.insert(0, "set", "swexrepo"); votes.insert(0, "prompt_id", ids)
    assert ((votes[[f"v_{k}" for k in K]].values >= 2).astype(int) == maj).all()
    fv = os.path.join(ROOT, "data", "stage1_swexrepo_votes.csv")
    votes.to_csv(fv, index=False, lineterminator="\n")
    open(fv + ".sha256", "w").write(hashlib.sha256(open(fv, "rb").read()).hexdigest() + "  " + os.path.basename(fv) + "\n")

    real = pd.read_csv(os.path.join(ROOT, "data", "stage1_labels_v3_2_majority.csv"))
    ce = real[real["source"] == "swe-bench"]
    short = {a: a.split(":")[1].split("-")[0] for a in ANN}
    L = [f"# Cross-repo SWE-bench candidates, v3.2 labels: {len(ids)} of {len(pool)} labelled by all 3", "",
         "| Type | Fleiss κ | " + " | ".join(f"κ {short[x]}–{short[y]}" for x, y in combinations(ANN, 2))
         + " | Unanimous | Pool prev. | Positives | SWE-bench-109 prev. |",
         "|---|---|" + "---|" * 3 + "---|---|---|---|"]
    for j, (k, t) in enumerate(zip(K, T)):
        M = np.stack([V[a][:, j] for a in ANN], 1)
        L.append(f"| {t} | {fleiss(M):.3f} | " + " | ".join(f"{cohen(V[x][:, j], V[y][:, j]):.3f}" for x, y in combinations(ANN, 2))
                 + f" | {(M.min(1) == M.max(1)).mean():.0%} | {maj[:, j].mean():.3f} | {int(maj[:, j].sum())} | {ce[k].mean():.3f} |")
    combos = pd.Series(["".join(map(str, r)) for r in maj]).value_counts().head(6)
    L += ["", "Most common F/P/D/C label patterns (majority): " + ", ".join(f"{c}: {n}" for c, n in combos.items()),
          "", f"Wrote {os.path.relpath(fn, ROOT)} and {os.path.relpath(fv, ROOT)}."]
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, "agreement.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
