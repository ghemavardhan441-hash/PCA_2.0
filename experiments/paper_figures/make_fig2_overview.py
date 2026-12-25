"""Paper Fig. 2: overview of the PCA pipeline (redrawn; detector is the fine-tuned UniXcoder model).
    python -I experiments/paper_figures/make_fig2_overview.py
"""
import os, sys, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "experiments", "stage1_relabel")); import make_stage1_figures as S1
OUT = os.path.join(ROOT, "verified_runs", "paper_figures")
INK, INK2 = S1.INK, S1.INK2
COLS = [  # (x, width, title, fill, edge, items)
    (0.0, 1.55, "Input", "#eef5fd", "#4a7fbf", ["Programming\nrequirement $P$", "Software\nrepository $\\mathcal{R}$"]),
    (1.85, 1.85, "Ambiguity detection\nand prioritization", "#fdf0ee", "#b5543f",
     ["Multi-label detector\n(fine-tuned UniXcoder)", "Ambiguity types\n$\\mathcal{T}=\\{T_f,T_p,T_d,T_c\\}$", "Type-specific thresholds\n$\\tau_t$ and priority $\\rho(t)$", "Output: $\\mathcal{A}_0$, $\\rho(t)$"]),
    (4.0, 1.95, "Repository context\nresolution", "#e9f6f5", "#2f8f86",
     ["Repository encoder\n(UniXcoder)", "Ambiguity-specific retrieval\n(target function masked)", "Highest-ranked\nrepository evidence", "Repository-support check\n($s \\geq \\theta$, $\\theta = 0.45$)", "Output: $\\mathcal{A}_{res}$, $\\mathcal{A}_{unres}$"]),
    (8.55, 1.85, "Clarified prompt\nconstruction", "#f6eef8", "#8a5a9e",
     ["Original requirement $P$", "+ Repository evidence", "+ Clarification answers", "Clarified requirement $P'$"]),
    (10.7, 1.7, "Code generation\nand evaluation", "#efeff7", "#5b5b8f",
     ["Target LLM", "Generated code", "Executable evaluation\n(CoderEval harness)"]),
]
H, Y0 = 4.6, 0.0
fig, ax = plt.subplots(figsize=(12.4, 4.4)); ax.set_xlim(-0.1, 12.5); ax.set_ylim(-0.15, H + 0.15); ax.axis("off")


def box(x, y, w, h, fill, edge, lw=1.2, dash=False, r=0.08):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fill, ec=edge, lw=lw, ls=(0, (3, 2)) if dash else "-"))


def arrow(x0, y0, x1, y1, col="#2f8fd8", lw=2.2, ms=14):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms, color=col, lw=lw))


def column(x, w, title, fill, edge, items, y=Y0, h=H):
    box(x, y, w, h, fill, edge, lw=1.4)
    box(x + 0.1, y + h - 0.78, w - 0.2, 0.62, "white", edge, lw=1.0)
    ax.text(x + w / 2, y + h - 0.47, title, ha="center", va="center", fontsize=8.6, fontweight="bold", color=INK)
    n = len(items); top = y + h - 0.95; bh = (top - y - 0.15 - 0.16 * (n - 1)) / n
    for k, it in enumerate(items):
        by = top - (k + 1) * bh - k * 0.16
        box(x + 0.12, by, w - 0.24, bh, "white", edge, lw=0.8, dash=True, r=0.04)
        ax.text(x + w / 2, by + bh / 2, it, ha="center", va="center", fontsize=7.4, color=INK)
        if k < n - 1:
            arrow(x + w / 2, by, x + w / 2, by - 0.16, col=INK2, lw=0.9, ms=7)


for c in COLS:
    column(*c)
# middle column: cascade (top) + clarification (bottom)
mx, mw = 6.25, 2.0
column(mx, mw, "Cascade pruning and\nclarification selection", "#f4f8e8", "#7d9a2e",
       ["Influence-adjusted scores\n$\\tilde{s}_{t'} = s_{t'}\\prod(1-I(t,t'))$", "Top-$k$ selection ($k = 3$)"], y=2.45, h=2.15)
column(mx, mw, "Targeted clarification\nand answer acquisition", "#fdf5e8", "#c08a2e",
       ["Clarification question\ngeneration", "Developer answer\nacquisition"], y=0.0, h=2.2)
arrow(mx + mw / 2, 2.45, mx + mw / 2, 2.22, lw=2.0)
yc = H / 2
for xa, xb in ((1.55, 1.85), (3.7, 4.0), (8.25, 8.55), (10.4, 10.7)):
    arrow(xa - 0.02, yc, xb + 0.02, yc)
arrow(5.95 - 0.02, 3.5, mx + 0.02, 3.5)
arrow(5.95 - 0.02, 1.1, mx + 0.02, 1.1)
S1.save(fig, OUT, "fig2_pca_overview")
print("ok")
