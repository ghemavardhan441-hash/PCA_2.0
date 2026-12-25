"""Stage 1 figures and Table 5 for the paper (replaces the submitted Figs. 3-6 and Table 5).

Fig. 3  precision / recall / F1 per ambiguity type at the validation-selected thresholds
Fig. 4  ROC and precision-recall curves per type (small multiples, operating point marked)
Fig. 5  confusion matrices per type at the operating thresholds
Fig. 6  priority ranking and cascade analysis: detected types per requirement, highest-priority type, top-k queue,
        queue reduction, ranking-weight sensitivity, directional influence matrix
Table 5 per-type threshold, precision, recall, F1, ROC-AUC, AP (markdown + LaTeX)

Detections are the main detector's out-of-fold predictions (seed ensemble of grouped 5-fold CV by task; thresholds tuned
on validation folds only), so no requirement is scored by a model that saw it. Figs. 3-5 and Table 5 use the 301 distinct
requirements. Fig. 6 runs the unchanged ranking and cascade procedure of the pipeline (rank = a*s + b*sum I, top-k,
cascade s' = s*(1 - I), a = 0.6, b = 0.4, k = 3) on every annotated requirement instance (one per generator and task, as
Stage 2 processes them), with the influence matrix learned from training-only pool labels.

    python -I experiments/stage1_relabel/make_stage1_figures.py --runs verified_runs/param_swepool
Writes verified_runs/final_stage1/figures/fig3..fig6 (.png 300 dpi + .pdf) and stage1_figures_numbers.md
"""
import argparse, hashlib, os, re, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import (f1_score, precision_score, recall_score, roc_auc_score, average_precision_score,
                             roc_curve, precision_recall_curve, confusion_matrix)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import ensemble_eval as E

K = E.K
NAMES = ["Functional", "Parametric", "Dependency", "Contextual"]
MAIN = "unixcoder+pool+swepool+pw+es+soft+freeze+ht+tag+pst"
ALPHA, BETA, TOPK = 0.6, 0.4, 3

# reference palette (light surface): categorical slots 1-3, blue sequential ramp, chrome inks
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SEQ = LinearSegmentedColormap.from_list("blue_seq", RAMP)

plt.rcParams.update({
    "font.family": "Arial", "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK, "text.color": INK, "axes.titlecolor": INK,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 300,
    "pdf.fonttype": 42, "ps.fonttype": 42, "figure.dpi": 150})


def grid_y(ax):
    ax.yaxis.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True)


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def letter(ax, s):
    ax.text(-0.02, 1.06, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")


# ---------------- ranking + cascade: same procedure as the submitted Stage 1 pipeline ----------------
def rank_and_cascade(s, tau, I, alpha, beta, k):
    det = [j for j in range(4) if s[j] >= tau[j]]
    if not det:
        return det, [], 0, 0
    r = sorted(det, key=lambda j: alpha * s[j] + beta * sum(I[j, o] for o in det if o != j), reverse=True)
    sel = r[:k]
    cur = {j: s[j] for j in sel}; remaining = list(sel); asked = 0; removed = 0; step = 0
    while remaining and step < k:
        c = remaining.pop(0); asked += 1
        for o in remaining[:]:
            cur[o] = cur[o] * (1 - I[c, o])
            if cur[o] < tau[o]:
                remaining.remove(o); removed += 1
        step += 1
    return det, r, asked, removed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "verified_runs", "final_stage1", "figures"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = {m: s for (l, m), s in E.collect(a.runs).items() if l == "new"}
    F, y, p, t = E.ensemble(R[MAIN])
    src = F["source"].values
    P = (p >= t).astype(int)
    n = len(y)
    N = ["# Stage 1 figures: numbers behind each figure", "",
         f"Requirements scored (Figs. 3-5, Table 5): {n} ({int((src == 'coderEval').sum())} CoderEval, {int((src == 'swe-bench').sum())} SWE-bench)."]

    # ---------- Table 5 ----------
    rows = []
    for j in range(4):
        rows.append(dict(type=NAMES[j], tau_ce=t[src == "coderEval", j].mean(), tau_swe=t[src == "swe-bench", j].mean(),
                         prec=precision_score(y[:, j], P[:, j], zero_division=0), rec=recall_score(y[:, j], P[:, j]),
                         f1=f1_score(y[:, j], P[:, j]), auc=roc_auc_score(y[:, j], p[:, j]), ap=average_precision_score(y[:, j], p[:, j]),
                         pos=int(y[:, j].sum())))
    T = pd.DataFrame(rows)
    N += ["", "## Table 5. Performance of the multi-label ambiguity detector", "",
          "| Ambiguity type | Positives | τ_t (CoderEval / SWE-bench) | Precision | Recall | F1 | ROC-AUC | AP |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        N.append(f"| {r['type']} | {r['pos']} | {r['tau_ce']:.2f} / {r['tau_swe']:.2f} | {r['prec']:.2f} | {r['rec']:.2f} | {r['f1']:.2f} | {r['auc']:.3f} | {r['ap']:.3f} |")
    N.append(f"| Macro average | – | – | {T.prec.mean():.2f} | {T.rec.mean():.2f} | {T.f1.mean():.3f} | {T.auc.mean():.3f} | {T.ap.mean():.3f} |")
    N += ["", "τ_t is the mean validation-selected threshold (it is tuned per fold and per benchmark).", "",
          "LaTeX:", "", "```latex", r"\begin{tabular}{lcccccc}", r"\toprule",
          r"Ambiguity type & $\tau_t$ (CE / SWE) & Precision & Recall & F1 & ROC-AUC & AP \\", r"\midrule"]
    for r in rows:
        N.append(f"{r['type']} & {r['tau_ce']:.2f} / {r['tau_swe']:.2f} & {r['prec']:.2f} & {r['rec']:.2f} & {r['f1']:.2f} & {r['auc']:.3f} & {r['ap']:.3f} \\\\")
    N += [r"\midrule", f"Macro average & -- & {T.prec.mean():.2f} & {T.rec.mean():.2f} & {T.f1.mean():.3f} & {T.auc.mean():.3f} & {T.ap.mean():.3f} \\\\",
          r"\bottomrule", r"\end{tabular}", "```"]

    # ---------- Fig. 3: P / R / F1 ----------
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    x = np.arange(4); w = 0.25
    for i, (col, nm, c) in enumerate((("prec", "Precision", BLUE), ("rec", "Recall", ORANGE), ("f1", "F1", AQUA))):
        v = T[col].values
        ax.bar(x + (i - 1) * w, v, w * 0.88, color=c, label=nm, zorder=2)
        for xi, vi in zip(x + (i - 1) * w, v):
            ax.text(xi, vi + 0.015, f"{vi:.2f}", ha="center", va="bottom", fontsize=6, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(NAMES); ax.set_ylim(0, 1.08); ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("Score"); grid_y(ax)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16), handlelength=1, columnspacing=1.2)
    save(fig, a.out, "fig3_detector_prf_by_type")
    N += ["", f"## Fig. 3  macro P/R/F1 = {T.prec.mean():.3f} / {T.rec.mean():.3f} / {T.f1.mean():.3f}"]

    # ---------- Fig. 4: ROC + PR small multiples ----------
    fig, axs = plt.subplots(2, 4, figsize=(7.2, 3.6), sharex=True, sharey=True)
    for j in range(4):
        fpr, tpr, _ = roc_curve(y[:, j], p[:, j]); pr, rc, _ = precision_recall_curve(y[:, j], p[:, j])
        op_fpr = ((P[:, j] == 1) & (y[:, j] == 0)).sum() / max((y[:, j] == 0).sum(), 1); op_tpr = rows[j]["rec"]
        A0 = axs[0, j]
        A0.plot([0, 1], [0, 1], color=AXIS, lw=0.8, ls=(0, (3, 2)))
        A0.plot(fpr, tpr, color=BLUE, lw=1.6)
        A0.plot(op_fpr, op_tpr, "o", ms=4.5, mfc="white", mec=INK, mew=1.0, zorder=5)
        A0.set_title(NAMES[j]); A0.text(0.96, 0.05, f"AUC = {rows[j]['auc']:.3f}", transform=A0.transAxes, ha="right", fontsize=7)
        A1 = axs[1, j]
        prev = y[:, j].mean()
        A1.axhline(prev, color=AXIS, lw=0.8, ls=(0, (3, 2)))
        A1.plot(rc, pr, color=BLUE, lw=1.6, drawstyle="steps-post")
        A1.plot(op_tpr, rows[j]["prec"], "o", ms=4.5, mfc="white", mec=INK, mew=1.0, zorder=5)
        A1.text(0.04, 0.05, f"AP = {rows[j]['ap']:.3f}", transform=A1.transAxes, ha="left", fontsize=7)
        for A in (A0, A1):
            A.set_xlim(-0.02, 1.02); A.set_ylim(-0.02, 1.04); A.set_xticks([0, 0.5, 1]); A.set_yticks([0, 0.5, 1]); A.set_xticklabels(["0", "0.5", "1"]); A.set_yticklabels(["0", "0.5", "1"])
            A.grid(True, color=GRID, lw=0.5); A.set_axisbelow(True)
        A0.set_xlabel("False positive rate"); A1.set_xlabel("Recall")
        A0.tick_params(labelbottom=True)
    axs[0, 0].set_ylabel("True positive rate"); axs[1, 0].set_ylabel("Precision")
    fig.text(0.5, -0.04, "○ operating point at the validation-selected threshold    - - chance level (ROC) / positive rate (PR)",
             ha="center", fontsize=7, color=INK2)
    fig.tight_layout(h_pad=1.2, w_pad=0.6)
    save(fig, a.out, "fig4_detector_roc_pr")

    # ---------- Fig. 5: confusion matrices ----------
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.0))
    vmax = n
    for j in range(4):
        cm = confusion_matrix(y[:, j], P[:, j], labels=[0, 1])
        A = axs[j]; A.imshow(cm, cmap=SEQ, vmin=0, vmax=vmax * 0.75)
        for r_ in range(2):
            for c_ in range(2):
                v = cm[r_, c_]; dark = v > vmax * 0.36
                A.text(c_, r_, f"{v}", ha="center", va="center", fontsize=9, fontweight="bold", color="white" if dark else INK)
        A.set_xticks([0, 1]); A.set_xticklabels(["Absent", "Present"]); A.set_yticks([0, 1])
        A.set_yticklabels(["Absent", "Present"] if j == 0 else ["", ""])
        A.set_xlabel("Predicted"); A.set_title(NAMES[j])
        for sp in A.spines.values():
            sp.set_visible(False)
        A.tick_params(length=0)
        N.append(f"Fig. 5 {NAMES[j]}: TN {cm[0, 0]}, FP {cm[0, 1]}, FN {cm[1, 0]}, TP {cm[1, 1]}")
    axs[0].set_ylabel("Annotated")
    fig.tight_layout(w_pad=0.8)
    save(fig, a.out, "fig5_detector_confusion")

    # ---------- Fig. 6: ranking + cascade on every requirement instance ----------
    Ipath = os.path.join(ROOT, "data", "stage1_influence_matrix_v3_2_norm.npy")
    Iraw = np.load(os.path.join(ROOT, "data", "stage1_influence_matrix_v3_2.npy")); I = np.load(Ipath)
    d = pd.read_excel(os.path.join(ROOT, "data", "annotations_LABELED.xlsx"))
    norm_ = lambda s_: re.sub(r"\s+", " ", str(s_)).strip()
    d = d[d.prompt.fillna("").map(norm_).str.len() > 0].copy()
    d["prompt_id"] = d.prompt.map(lambda s_: hashlib.sha256(norm_(s_).encode("utf-8")).hexdigest()[:16])
    pos = pd.Series(range(n), index=F["prompt_id"].values)
    assert d.prompt_id.isin(pos.index).all()
    ix = pos.loc[d.prompt_id].values
    S, TAU = p[ix], t[ix]

    def run(alpha, beta, k):
        out = [rank_and_cascade(S[i], TAU[i], I, alpha, beta, k) for i in range(len(S))]
        return out

    base = run(ALPHA, BETA, TOPK)
    ndet = np.array([len(o[0]) for o in base]); total = ndet.sum()
    first = pd.Series([NAMES[o[1][0]] for o in base if o[1]]).value_counts().reindex(NAMES).fillna(0).astype(int)
    tk = {}
    for k in (1, 2, 3):
        o = run(ALPHA, BETA, k); tk[k] = (sum(x[2] for x in o), sum(x[3] for x in o), sum(min(len(x[0]), k) for x in o))
    asked3, removed3, sel3 = tk[3]
    sens = []
    for al in np.round(np.arange(0.3, 0.91, 0.1), 1):
        o = run(al, round(1 - al, 1), TOPK); sel = sum(min(len(x[0]), TOPK) for x in o); rem = sum(x[3] for x in o)
        sens.append((al, sum(x[2] for x in o), rem, sel, 100 * rem / sel))
    N += ["", f"## Fig. 6 (n = {len(S)} requirement instances: {d.source_dataset.value_counts().to_dict()})",
          f"- detected ambiguity instances: {total}; requirements with none detected: {(ndet == 0).sum()}",
          f"- types per requirement 0-4: {np.bincount(ndet, minlength=5).tolist()}",
          f"- highest-priority type: {first.to_dict()}",
          "- top-k (questions asked / removed by cascade / selected): " + "; ".join(f"k={k}: {v[0]} / {v[1]} / {v[2]}" for k, v in tk.items()),
          f"- queue: detected {total} -> top-{TOPK} {sel3} -> after cascade {asked3}; cascade removes {removed3} "
          f"({100 * removed3 / sel3:.1f}% of the top-{TOPK} queue); total reduction vs detected {100 * (total - asked3) / total:.1f}%",
          "- sensitivity (alpha, asked, removed, selected, % removed): " + "; ".join(f"{s_[0]:.1f}: {s_[1]}, {s_[2]}, {s_[3]}, {s_[4]:.1f}%" for s_ in sens)]

    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.6))
    A = axs[0, 0]; cnt = np.bincount(ndet, minlength=5)
    A.bar(range(5), cnt, 0.62, color=BLUE, zorder=2)
    for i_, v in enumerate(cnt):
        A.text(i_, v + cnt.max() * 0.02, str(v), ha="center", va="bottom", fontsize=6.5)
    A.set_xticks(range(5)); A.set_xlabel("Ambiguity types detected per requirement"); A.set_ylabel("Requirements")
    A.set_title("Detected ambiguity distribution", loc="left"); grid_y(A); A.set_ylim(0, cnt.max() * 1.15); letter(A, "a")

    A = axs[0, 1]
    A.bar(range(4), first.values, 0.62, color=BLUE, zorder=2)
    for i_, v in enumerate(first.values):
        A.text(i_, v + first.max() * 0.02, str(v), ha="center", va="bottom", fontsize=6.5)
    A.set_xticks(range(4)); A.set_xticklabels(["Func.", "Param.", "Dep.", "Context."]); A.set_ylabel("Requirements")
    A.set_title("Highest-priority ambiguity type", loc="left"); grid_y(A); A.set_ylim(0, first.max() * 1.15); letter(A, "b")

    A = axs[0, 2]; ks = [1, 2, 3]; w = 0.36
    asked = [tk[k][0] for k in ks]; rem = [tk[k][1] for k in ks]
    A.bar(np.arange(3) - w / 2, asked, w * 0.9, color=BLUE, label="Clarifications needed", zorder=2)
    A.bar(np.arange(3) + w / 2, rem, w * 0.9, color=ORANGE, label="Removed by cascade", zorder=2)
    top = max(asked)
    for i_, (u, v) in enumerate(zip(asked, rem)):
        A.text(i_ - w / 2, u + top * 0.02, str(u), ha="center", va="bottom", fontsize=6.5)
        A.text(i_ + w / 2, v + top * 0.02, str(v), ha="center", va="bottom", fontsize=6.5)
    A.set_xticks(range(3)); A.set_xticklabels([f"k = {k}" for k in ks]); A.set_ylabel("Ambiguity instances")
    A.set_title("Top-k selection and cascade", loc="left"); grid_y(A); A.set_ylim(0, top * 1.12)
    A.legend(loc="lower center", bbox_to_anchor=(0.5, -0.36), ncol=2, fontsize=6.8, handlelength=1, columnspacing=0.8); letter(A, "c")

    A = axs[1, 0]
    labs = ["Detected", f"After top-{TOPK}", "After cascade"]; vals = [total, sel3, asked3]
    A.barh(range(3)[::-1], vals, 0.55, color=BLUE, zorder=2)
    for i_, v in zip(range(3)[::-1], vals):
        A.text(v + total * 0.015, i_, f"{v:,}", va="center", fontsize=6.8)
    A.set_yticks(range(3)[::-1]); A.set_yticklabels(labs); A.set_xlabel("Ambiguity instances"); A.set_xlim(0, total * 1.18)
    A.xaxis.grid(True, color=GRID, lw=0.6); A.set_axisbelow(True)
    A.set_title(f"Clarification queue (−{100 * (total - asked3) / total:.1f}%)", loc="left"); letter(A, "d")

    A = axs[1, 1]; al = [s_[0] for s_ in sens]; pr_ = [s_[4] for s_ in sens]
    A.plot(al, pr_, color=BLUE, lw=1.6, marker="o", ms=4, mfc=BLUE, mec="white", mew=0.8, zorder=3)
    iu = al.index(ALPHA); A.plot(ALPHA, pr_[iu], "o", ms=6.5, mfc="white", mec=INK, mew=1.0, zorder=4)
    A.annotate(f"used: α = {ALPHA}", (ALPHA, pr_[iu]), xytext=(4, 7), textcoords="offset points", fontsize=6.8, color=INK)
    A.set_xlabel("Severity weight α  (β = 1 − α)"); A.set_ylabel(f"Removed from top-{TOPK} queue (%)")
    lo, hi = min(pr_), max(pr_); pad = max(1.0, (hi - lo) * 0.3); A.set_ylim(lo - pad, hi + pad)
    A.set_xticks(al); A.grid(True, color=GRID, lw=0.5); A.set_axisbelow(True)
    A.set_title("Ranking-weight sensitivity", loc="left"); letter(A, "e")

    A = axs[1, 2]
    M = Iraw.copy(); show = np.ma.masked_where(np.eye(4, dtype=bool), M)
    A.imshow(show, cmap=SEQ, vmin=0, vmax=max(M.max(), 1e-9))
    for r_ in range(4):
        for c_ in range(4):
            if r_ == c_:
                A.text(c_, r_, "–", ha="center", va="center", fontsize=7, color=INK2)
            else:
                v = M[r_, c_]; A.text(c_, r_, f"{v:.2f}", ha="center", va="center", fontsize=6.8,
                                      color="white" if v > M.max() * 0.55 else INK)
    short = ["Func.", "Param.", "Dep.", "Context."]
    A.set_xticks(range(4)); A.set_xticklabels(short); A.set_yticks(range(4)); A.set_yticklabels(short)
    A.set_xlabel("Influenced type t′"); A.set_ylabel("Resolved type t")
    for sp in A.spines.values():
        sp.set_visible(False)
    A.tick_params(length=0); A.set_title("Influence I(t → t′)", loc="left"); letter(A, "f")
    fig.tight_layout(h_pad=1.6, w_pad=1.2)
    save(fig, a.out, "fig6_priority_cascade")

    with open(os.path.join(a.out, "..", "stage1_figures_numbers.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(N) + "\n")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("\n".join(N))


if __name__ == "__main__":
    main()
