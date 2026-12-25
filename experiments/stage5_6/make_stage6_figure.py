"""Fig. 8: end-to-end Pass@1 by condition and target model (CoderEval). python -I experiments/stage5_6/make_stage6_figure.py"""
import json, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "experiments", "stage1_relabel")); import make_stage1_figures as S1
HZ = os.path.join(ROOT, "outputs", "stage6", "harness")
T = [("deepseek", "DeepSeek-V4.1-Flash"), ("gpt", "GPT-4.1-mini"), ("gemini", "Gemini-3.5-Flash-Lite")]
C = [("baseline", "Baseline"), ("ctx_only", "Repository context only"), ("qa_only", "Clarification only"), ("nodet", "PCA without detector"), ("pca", "PCA (full)")]
COL = ["#c2c2c2", S1.ORANGE, S1.AQUA, "#9ec5f4", S1.BLUE]
def L(p): return {json.loads(l)["_id"]: any(g["is_pass"] for g in json.loads(l)["generate_results"]) for l in open(p, encoding="utf-8") if l.strip()}
v = {(c, t): 100 * np.mean(list(L(os.path.join(HZ, f"{c}_{t}.jsonl_out.jsonl")).values())) for c, _ in C for t, _ in T}
plt.rcParams.update({"font.family": "Arial"})
f, ax = plt.subplots(figsize=(5.2, 2.6)); x = np.arange(3); w = 0.16
for i, ((c, cn), col) in enumerate(zip(C, COL)):
    ys = [v[(c, t)] for t, _ in T]; xs = x + (i - 2) * w
    ax.bar(xs, ys, w * 0.9, color=col, label=cn, zorder=2)
    for xx, yy in zip(xs, ys):
        ax.text(xx, yy + 0.4, f"{yy:.1f}", ha="center", va="bottom", fontsize=5.2, color=S1.INK)
ax.set_xticks(x); ax.set_xticklabels([n for _, n in T], fontsize=7.5); ax.set_ylabel("Pass@1 (%)"); ax.set_ylim(0, 25)
ax.yaxis.grid(True, color=S1.GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.16), fontsize=6.2, handlelength=1, columnspacing=0.8)
S1.save(f, os.path.join(ROOT, "verified_runs", "final_stage6", "figures"), "fig8_end_to_end_ablation")
