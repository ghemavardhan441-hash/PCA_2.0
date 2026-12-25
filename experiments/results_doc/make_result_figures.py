"""End-to-end result figures + numbers for the results document (same style as the Stage 1-3 figures).

    python -I experiments/results_doc/make_result_figures.py --out results_figures

Reads the scored harness files in outputs/e1/harness. Writes PNG (300 dpi) figures and results_numbers.json.
Generators without a complete 3-run fixed-PCA result (e.g. Gemini while it is still running) are left out automatically.
"""
import argparse, json, os
from math import comb
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
H = os.path.join(ROOT, "outputs", "e1", "harness")
BENCH = os.environ.get("CODEREVAL_JSON", os.path.join(ROOT, "data", "CoderEval4Python.json"))  # set CODEREVAL_JSON to your copy

BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
GREY = "#a3a3a3"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": "Arial", "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK, "text.color": INK, "axes.titlecolor": INK,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.dpi": 300, "figure.dpi": 150})

METHODS = [("direct", "Baseline", GREY), ("rag", "Standard RAG", ORANGE), ("clarifygptinf", "ClarifyGPT", AQUA),
           ("repocoder", "RepoCoder", VIOLET), ("pcainf", "PCA", BLUE)]
GENS = [("gpt41mini", "GPT-4.1-mini", None), ("gpt41", "GPT-4.1", None),
        ("deepseek", "DeepSeek V4.1 Flash", "deepseek"), ("gem35lite", "Gemini 3.5 Flash-Lite", "gemini")]

L = lambda p: {json.loads(l)["_id"]: any(x["is_pass"] for x in json.loads(l)["generate_results"]) for l in open(p, encoding="utf-8") if l.strip()}
mcn = lambda a, b: 1.0 if a + b == 0 else min(1.0, 2 * sum(comb(a + b, k) for k in range(min(a, b) + 1)) / 2 ** (a + b))


def ci(d):
    rng = np.random.default_rng(0); bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
    return float(100 * d.mean()), float(100 * np.percentile(bs, 2.5)), float(100 * np.percentile(bs, 97.5))


def runs(m, g):
    fs = [os.path.join(H, f"{m}r{r}_{g}.jsonl_out.jsonl") for r in (1, 2, 3)]
    return [L(f) for f in fs] if all(os.path.exists(f) for f in fs) else None


def paired(Xa, Xb):
    d, lo, hi = ci(Xa.mean(0) - Xb.mean(0)); ya, yb = Xa.mean(0) >= 2 / 3, Xb.mean(0) >= 2 / 3
    w, l = int((ya & ~yb).sum()), int((yb & ~ya).sum())
    return dict(diff=d, lo=lo, hi=hi, wins=w, losses=l, p=mcn(w, l))


def grid_y(ax):
    ax.yaxis.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True)


def save(fig, out, name):
    fig.savefig(os.path.join(out, name + ".png"), bbox_inches="tight", facecolor="white"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    ref = L(os.path.join(ROOT, "outputs", "diag", "reference_all.jsonl_out.jsonl"))
    ce = {r["_id"]: r for r in json.load(open(BENCH, encoding="utf-8"))["RECORDS"]}
    dev = set(open(os.path.join(ROOT, "data", "dev_repositories.txt"), encoding="utf-8").read().split())
    D = pd.read_csv(os.path.join(ROOT, "outputs", "diag", "rootcause_e1.csv")); D = D[D.eligible].set_index("sid")
    gpt_ids = list(D.index); qa_gpt = set(D.index[D.pca_has_qa])
    N = {"generators": {}, "e1": {}, "subsets": {}}

    # ---------- baseline vs PCA per generator ----------
    main_rows = []
    for g, name, track in GENS:
        b, p = runs("direct", g), runs("pcainf", g)
        if not b or not p:
            print(f"skip {name}: incomplete runs"); continue
        ids = gpt_ids if track is None else sorted(s for s in p[0] if ref.get(s) and all(s in d for d in b + p))
        Xb = np.array([[d[s] for s in ids] for d in b], float); Xp = np.array([[d[s] for s in ids] for d in p], float)
        rb, rp = 100 * Xb.mean(1), 100 * Xp.mean(1)
        row = dict(name=name, n=len(ids), base=float(rb.mean()), base_sd=float(rb.std(ddof=1)), pca=float(rp.mean()),
                   pca_sd=float(rp.std(ddof=1)), base_runs=rb.round(2).tolist(), pca_runs=rp.round(2).tolist(), **paired(Xp, Xb))
        old = runs("pca", g)
        if old:
            Xo = np.array([[d[s] for s in ids] for d in old], float); ro = 100 * Xo.mean(1)
            row.update(submitted=float(ro.mean()), submitted_sd=float(ro.std(ddof=1)))
        N["generators"][g] = row; main_rows.append(row)
    fig, ax = plt.subplots(figsize=(5.6, 2.7)); x = np.arange(len(main_rows)); w = 0.36
    for i, (key, lab, col) in enumerate((("base", "Baseline", GREY), ("pca", "PCA", BLUE))):
        v = [r[key] for r in main_rows]; e = [r[key + "_sd"] for r in main_rows]
        ax.bar(x + (i - 0.5) * w, v, w * 0.9, yerr=e, color=col, label=lab, zorder=2, error_kw=dict(lw=0.7, capsize=2, ecolor=INK2))
        for xi, vi, ei in zip(x + (i - 0.5) * w, v, e):
            ax.text(xi, vi + ei + 0.5, f"{vi:.1f}", ha="center", va="bottom", fontsize=7)
    for xi, r in zip(x, main_rows):
        ax.text(xi, max(rr["pca"] + rr["pca_sd"] for rr in main_rows) + 4.2, f"+{r['diff']:.1f} pp", ha="center", fontsize=7.5, fontweight="bold", color=BLUE)
    ax.set_xticks(x); ax.set_xticklabels([f"{r['name']}\n(n = {r['n']})" for r in main_rows])
    ax.set_ylabel("Pass@1 (%)"); ax.set_ylim(0, max(r["pca"] for r in main_rows) + 9); grid_y(ax)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.12), handlelength=1)
    save(fig, a.out, "Fig09_baseline_vs_pca_by_generator")

    # ---------- E1: method comparison (GPT generators) ----------
    X = {}
    for g in ("gpt41mini", "gpt41"):
        for m, _, _ in METHODS:
            X[(g, m)] = np.array([[d[s] for s in gpt_ids] for d in runs(m, g)], float)
        N["e1"][g] = {m: dict(mean=float(100 * X[(g, m)].mean(1).mean()), sd=float(100 * X[(g, m)].mean(1).std(ddof=1)),
                              **({} if m == "pcainf" else {"pca_minus": paired(X[(g, "pcainf")], X[(g, m)])})) for m, _, _ in METHODS}
        Xo = np.array([[d[s] for s in gpt_ids] for d in runs("clarifygpt", g)], float)
        N["e1"][g]["clarifygpt_original"] = dict(mean=float(100 * Xo.mean(1).mean()), sd=float(100 * Xo.mean(1).std(ddof=1)),
                                                 pca_minus=paired(X[(g, "pcainf")], Xo))
    fig, ax = plt.subplots(figsize=(5.6, 2.7)); x = np.arange(2); w = 0.16
    for i, (m, lab, col) in enumerate(METHODS):
        v = [N["e1"][g][m]["mean"] for g in ("gpt41mini", "gpt41")]; e = [N["e1"][g][m]["sd"] for g in ("gpt41mini", "gpt41")]
        xs = x + (i - 2) * w
        ax.bar(xs, v, w * 0.9, yerr=e, color=col, label=lab, zorder=2, error_kw=dict(lw=0.6, capsize=1.5, ecolor=INK2))
        for xi, vi, ei in zip(xs, v, e):
            ax.text(xi, vi + ei + 0.4, f"{vi:.1f}", ha="center", va="bottom", fontsize=6.3, fontweight="bold" if m == "pcainf" else None)
    ax.set_xticks(x); ax.set_xticklabels(["GPT-4.1-mini", "GPT-4.1"]); ax.set_ylabel("Pass@1 (%)"); ax.set_ylim(0, 30); grid_y(ax)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.13), handlelength=1, columnspacing=1.0)
    save(fig, a.out, "Fig10_method_comparison")

    # ---------- paired outcomes: PCA vs each method ----------
    comps = [m for m, _, _ in METHODS if m != "pcainf"]; labs = {m: l for m, l, _ in METHODS}
    fig, axs = plt.subplots(1, 2, figsize=(6.2, 2.1), sharey=True, gridspec_kw=dict(wspace=0.45))
    for ax, g, t in zip(axs, ("gpt41mini", "gpt41"), ("GPT-4.1-mini", "GPT-4.1")):
        y = np.arange(len(comps))[::-1]
        W = [N["e1"][g][m]["pca_minus"]["wins"] for m in comps]; Ls = [N["e1"][g][m]["pca_minus"]["losses"] for m in comps]
        ax.barh(y, W, 0.6, color=BLUE, zorder=2, label="PCA passes, other fails"); ax.barh(y, [-v for v in Ls], 0.6, color=GREY, zorder=2, label="Other passes, PCA fails")
        for yi, wv, lv, m in zip(y, W, Ls, comps):
            pv = N["e1"][g][m]["pca_minus"]["p"]
            ax.text(wv + 0.4, yi, f"{wv}", va="center", fontsize=6.8); ax.text(-lv - 0.4, yi, f"{lv}", va="center", ha="right", fontsize=6.8)
            ax.text(1.03, yi, f"p = {pv:.3f}" if pv >= 0.001 else "p < 0.001", va="center", ha="left", fontsize=6.5, color=INK2,
                    transform=ax.get_yaxis_transform())
        ax.axvline(0, color=AXIS, lw=0.8); ax.set_xlim(-10, 21); ax.set_title(t); ax.set_xlabel("Tasks (majority of 3 runs)")
        ax.xaxis.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True)
        ax.set_yticks(y); ax.set_yticklabels([f"vs {labs[m]}" for m in comps])
    axs[0].legend(ncol=2, loc="upper center", bbox_to_anchor=(1.2, 1.32), handlelength=1)
    save(fig, a.out, "Fig11_paired_outcomes")

    # ---------- component contribution (GPT-4.1-mini, run 1, same tasks) ----------
    r1 = {m: L(os.path.join(H, f"{m}r1_gpt41mini.jsonl_out.jsonl")) for m in ("direct", "rag", "pcafix", "pcainf")}
    comp = [("Baseline", "direct", GREY), ("+ repository\nsnippets", "rag", ORANGE),
            ("+ Q&A,\nrepository-only\nanswers", "pcafix", "#9dc8f7"), ("+ Q&A,\ninformed\nanswers (PCA)", "pcainf", BLUE)]
    vals = [100 * np.mean([r1[m][s] for s in gpt_ids]) for _, m, _ in comp]
    qv = [100 * np.mean([r1[m][s] for s in qa_gpt]) for _, m, _ in comp]
    N["component_run1"] = {m: dict(all=v, with_questions=q) for (_, m, _), v, q in zip(comp, vals, qv)}
    fig, axs = plt.subplots(1, 2, figsize=(6.2, 2.5), sharey=True)
    for ax, vv, t in zip(axs, (vals, qv), (f"All tasks (n = {len(gpt_ids)})", f"Tasks where PCA asks questions (n = {len(qa_gpt)})")):
        xs = np.arange(len(comp)); ax.bar(xs, vv, 0.62, color=[c for _, _, c in comp], zorder=2)
        for xi, v in zip(xs, vv):
            ax.text(xi, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(xs); ax.set_xticklabels([c[0] for c in comp], fontsize=6.8); ax.set_title(t); grid_y(ax); ax.set_ylim(0, 31)
    axs[0].set_ylabel("Pass@1 (%), GPT-4.1-mini, run 1")
    save(fig, a.out, "Fig12_component_contribution")

    # ---------- subsets ----------
    subs = [("Tasks where PCA asks questions", [i for i, s in enumerate(gpt_ids) if s in qa_gpt]),
            ("Held-out test repositories", [i for i, s in enumerate(gpt_ids) if D.loc[s, "repo"] not in dev])]
    fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.5), sharey=True)
    for ax, (t, S) in zip(axs, subs):
        xg = np.arange(2); w = 0.16; N["subsets"][t] = {"n": len(S)}
        for i, (m, lab, col) in enumerate(METHODS):
            v = [100 * X[(g, m)][:, S].mean() for g in ("gpt41mini", "gpt41")]; xs = xg + (i - 2) * w
            N["subsets"][t][m] = v
            ax.bar(xs, v, w * 0.9, color=col, label=lab, zorder=2)
            for xi, vi in zip(xs, v):
                ax.text(xi, vi + 0.4, f"{vi:.0f}", ha="center", va="bottom", fontsize=6)
        ax.set_xticks(xg); ax.set_xticklabels(["GPT-4.1-mini", "GPT-4.1"]); ax.set_title(f"{t} (n = {len(S)})"); grid_y(ax); ax.set_ylim(0, 36)
    axs[0].set_ylabel("Pass@1 (%), 3-run mean")
    axs[0].legend(ncol=5, loc="upper center", bbox_to_anchor=(1.05, 1.25), handlelength=1, columnspacing=1.0)
    save(fig, a.out, "Fig13_subsets")

    json.dump(N, open(os.path.join(a.out, "results_numbers.json"), "w", encoding="utf-8"), indent=1)
    print("figures written to", a.out, "| generators:", [r["name"] for r in main_rows])


if __name__ == "__main__":
    main()
