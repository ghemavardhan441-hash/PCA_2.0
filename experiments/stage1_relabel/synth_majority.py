"""Majority vote and agreement for the synthetic training prompts (v3.2 rules, 3 chat annotators).

Reads outputs/stage1_relabel_v3_2_synth/raw/manual_*.jsonl (written by import_chat_labels.py),
keeps prompts labelled by all three, and writes
  data/stage1_synth530_labels_v3_2.csv (+ .sha256)   prompt_id, func, param, dep, ctx, n_annotators
  outputs/stage1_relabel_v3_2_synth/agreement.md     Fleiss / pairwise Cohen kappa, prevalence
Safe to rerun after each new batch.
"""
import hashlib, json, os, glob
from itertools import combinations
import sys
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "outputs", "stage1_relabel_v3_2_synth")
K, T = ["func", "param", "dep", "ctx"], ["Functional", "Parametric", "Dependency", "Contextual"]
ANN = ["manual:claude-opus-5.5-chat", "manual:chatgpt-thinking-chat", "manual:gemini-chat-high-thinking"]


def cohen(a, b):
    a, b = np.asarray(a), np.asarray(b); po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def fleiss(M):
    n = M.shape[1]; p1 = M.sum(1); P = ((p1 * (p1 - 1) + (n - p1) * (n - p1 - 1)) / (n * (n - 1))).mean()
    pj = M.mean(); Pe = pj ** 2 + (1 - pj) ** 2
    return float("nan") if Pe == 1 else (P - Pe) / (1 - Pe)


def main():
    lab = {}
    for a in ANN:
        fn = os.path.join(OUT, "raw", a.replace(":", "_") + ".jsonl")
        lab[a] = {r["prompt_id"]: r["labels"] for r in map(json.loads, open(fn, encoding="utf-8")) if r.get("labels")}
    ids = sorted(set.intersection(*(set(d) for d in lab.values())))
    V = {a: np.array([[lab[a][i][k] for k in K] for i in ids]) for a in ANN}
    maj = (sum(V.values()) >= 2).astype(int)
    out = pd.DataFrame(maj, columns=K); out.insert(0, "prompt_id", ids); out["n_annotators"] = 3
    fn = os.path.join(ROOT, "data", "stage1_synth530_labels_v3_2.csv")
    out.to_csv(fn, index=False, lineterminator="\n")
    open(fn + ".sha256", "w").write(hashlib.sha256(open(fn, "rb").read()).hexdigest() + "  " + os.path.basename(fn) + "\n")

    gen = pd.read_csv(os.path.join(ROOT, "data", "stage1_synth530_prompts.csv")).set_index("prompt_id").loc[ids]
    real = pd.read_csv(os.path.join(ROOT, "data", "stage1_labels_v3_2_majority.csv"))
    short = {a: a.split(":")[1].split("-")[0] for a in ANN}
    L = [f"# Synthetic prompts, v3.2 labels: {len(ids)} of 530 labelled by all 3", "",
         "| Type | Fleiss κ | " + " | ".join(f"κ {short[x]}–{short[y]}" for x, y in combinations(ANN, 2))
         + " | Unanimous | Majority prev. | Real-301 prev. | Generator prev. | κ majority vs generator |",
         "|---|---|" + "---|" * 3 + "---|---|---|---|---|"]
    for j, (k, t) in enumerate(zip(K, T)):
        M = np.stack([V[a][:, j] for a in ANN], 1)
        L.append(f"| {t} | {fleiss(M):.3f} | " + " | ".join(f"{cohen(V[x][:, j], V[y][:, j]):.3f}" for x, y in combinations(ANN, 2))
                 + f" | {(M.min(1) == M.max(1)).mean():.0%} | {maj[:, j].mean():.3f} | {real[k].mean():.3f} | "
                 f"{gen[f'gen_{k}'].mean():.3f} | {cohen(maj[:, j], gen[f'gen_{k}'].values):.3f} |")
    combos = pd.Series(["".join(map(str, r)) for r in maj]).value_counts().head(6)
    L += ["", "Most common F/P/D/C label patterns (majority): " + ", ".join(f"{c}: {n}" for c, n in combos.items()),
          "", f"Wrote {os.path.relpath(fn, ROOT)}."]
    open(os.path.join(OUT, "agreement.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
