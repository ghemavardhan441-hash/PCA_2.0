"""Stage 3 evaluation: BERTScore of generated clarification questions vs reference questions (same setting as the
submitted run: bert_score default English model roberta-large, no baseline rescaling), overall and per type; Fig. 7b.
    python -I experiments/stage3/stage3_bertscore.py
"""
import json, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "experiments", "stage1_relabel"))
import make_stage1_figures as S1
K = ["func", "param", "dep", "ctx"]; NAMES = S1.NAMES


def main():
    from bert_score import score
    out = os.path.join(ROOT, "verified_runs", "final_stage3"); fig = os.path.join(out, "figures"); os.makedirs(fig, exist_ok=True)
    Q = json.load(open(os.path.join(ROOT, "outputs", "stage3", "questions.json"), encoding="utf-8"))
    R = pd.read_csv(os.path.join(ROOT, "outputs", "stage3", "stage3_rows.csv"))
    V = [v for v in Q.values() if v.get("q_reference")]
    P, Rc, F = score([v["q_generated"] for v in V], [v["q_reference"] for v in V], lang="en", verbose=False)
    D = pd.DataFrame(dict(type=[v["amb_type"] for v in V], P=P.numpy(), R=Rc.numpy(), F1=F.numpy()))
    D.to_csv(os.path.join(ROOT, "outputs", "stage3", "bertscore.csv"), index=False)
    L = ["# Stage 3 results: cascade pruning and clarification questions", "",
         f"Requirement instances: {len(R)}. Detected {R.n_det.sum()} → repository evidence {R.n_res.sum()} → unresolved {R.n_unres.sum()} "
         f"→ after cascade pruning {R.n_cand.sum()} (−{R.n_unres.sum() - R.n_cand.sum()}, {100*(1 - R.n_cand.sum()/R.n_unres.sum()):.1f}%) "
         f"→ asked (k = 3) {R.n_ask.sum()}.",
         f"Requirement instances with at least one question: {(R.n_ask > 0).sum()} of {len(R)}; mean questions per requirement {R.n_ask.mean():.2f}.", "",
         "| Ambiguity type | Unresolved | Pruned by cascade | Asked |", "|---|---|---|---|"]
    for j, k in enumerate(K):
        L.append(f"| {NAMES[j]} | {R[f'unres_{k}'].sum()} | {R[f'pruned_{k}'].sum()} | {R[f'ask_{k}'].sum()} |")
    L += ["", f"## BERTScore vs reference questions (n = {len(D)} questions with a reference)", "",
          "| Ambiguity type | n | Precision | Recall | F1 |", "|---|---|---|---|---|"]
    for j, k in enumerate(K):
        g = D[D.type == k]
        L.append(f"| {NAMES[j]} | {len(g)} | {g.P.mean():.3f} | {g.R.mean():.3f} | {g.F1.mean():.3f} |")
    L.append(f"| **All** | {len(D)} | {D.P.mean():.3f} | {D.R.mean():.3f} | {D.F1.mean():.3f} |")
    plt.rcParams.update({"font.family": "Arial"})
    f, ax = plt.subplots(figsize=(3.5, 2.3)); x = np.arange(4); w = 0.26
    for i, (m, col) in enumerate([("P", S1.BLUE), ("R", S1.ORANGE), ("F1", S1.AQUA)]):
        v = [D[D.type == k][m].mean() for k in K]
        ax.bar(x + (i - 1) * w, v, w * 0.92, color=col, label={"P": "Precision", "R": "Recall", "F1": "F1"}[m], zorder=2)
    ax.set_xticks(x); ax.set_xticklabels(NAMES, fontsize=7); ax.set_ylim(0.80, 0.92); ax.set_ylabel("BERTScore")
    ax.yaxis.grid(True, color=S1.GRID, lw=0.6); ax.set_axisbelow(True)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.17), handlelength=1)
    ax.text(0.02, 0.94, f"Overall F1 = {D.F1.mean():.3f}", transform=ax.transAxes, ha="left", va="top", fontsize=7, color=S1.INK2)
    S1.save(f, fig, "fig7b_question_bertscore")
    open(os.path.join(out, "stage3_results.md"), "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace"); print("\n".join(L))


if __name__ == "__main__":
    main()
