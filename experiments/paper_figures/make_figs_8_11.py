"""Paper Figs. 8-11 from the leak-free Stage 6 outputs (and the controlled HumanEval study).
    python -I experiments/paper_figures/make_figs_8_11.py
Writes PNG (300 dpi) + PDF to verified_runs/paper_figures/.
"""
import csv, json, os, sys
from collections import defaultdict
from math import comb
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "experiments", "stage1_relabel")); import make_stage1_figures as S1
HZ = os.path.join(ROOT, "outputs", "stage6", "harness"); OUT = os.path.join(ROOT, "verified_runs", "paper_figures"); os.makedirs(OUT, exist_ok=True)
T = [("deepseek", "DeepSeek-V4.1-Flash"), ("gpt", "GPT-4.1-mini"), ("gemini", "Gemini-3.5-Flash-Lite")]
GREY, RED, GREEN = "#b5b5b5", "#d64545", "#2e9e6a"
TYPES = [("func", "Functional"), ("param", "Parametric"), ("dep", "Dependency"), ("ctx", "Contextual")]


def L(name):
    p = os.path.join(HZ, name + ".jsonl_out.jsonl")
    return {json.loads(l)["_id"]: any(g["is_pass"] for g in json.loads(l)["generate_results"]) for l in open(p, encoding="utf-8") if l.strip()}


def fname(r, c, t): return f"{c}_{t}" if r == 1 else f"rep{r}-{c}_{t}"


def mcnemar(b01, b10):
    n = b01 + b10; return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b01, b10) + 1)) / 2 ** n)


def pfmt(p): return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


P5 = json.load(open(os.path.join(ROOT, "outputs", "stage5", "clarified_prompts.json"), encoding="utf-8"))
ndet = {(v["llm"], v["sample_id"]): v["n_detected"] for v in P5.values()}
types_of = defaultdict(set)
for r in csv.DictReader(open(os.path.join(ROOT, "outputs", "stage2", "stage2_instances.csv"), encoding="utf-8")):
    types_of[(r["llm"], r["sample_id"])].add(r["type"])

# per run, per track: baseline and PCA pass dicts on common ids
R = {}
for r in (1, 2, 3):
    for t, _ in T:
        b, c = L(fname(r, "baseline", t)), L(fname(r, "pca", t)); ids = sorted(set(b) & set(c))
        R[(r, t)] = (ids, b, c)

# ---------- Fig. 8a: Pass@1 baseline vs PCA, mean +- SD over 3 runs ----------
groups = [(t, n) for t, n in T] + [("pooled", "Pooled")]
mb, sb, mc, sc = [], [], [], []
for t, _ in groups:
    B, C = [], []
    for r in (1, 2, 3):
        tracks = [x for x, _ in T] if t == "pooled" else [t]
        bb = [R[(r, x)][1][i] for x in tracks for i in R[(r, x)][0]]; cc = [R[(r, x)][2][i] for x in tracks for i in R[(r, x)][0]]
        B.append(100 * np.mean(bb)); C.append(100 * np.mean(cc))
    mb.append(np.mean(B)); sb.append(np.std(B, ddof=1)); mc.append(np.mean(C)); sc.append(np.std(C, ddof=1))
f, ax = plt.subplots(figsize=(4.6, 2.8)); x = np.arange(len(groups)); w = 0.36
ax.bar(x - w / 2, mb, w, yerr=sb, color=GREY, label="Original requirement", capsize=2, error_kw=dict(lw=0.7, ecolor=S1.INK2), zorder=2)
ax.bar(x + w / 2, mc, w, yerr=sc, color=S1.BLUE, label="PCA-clarified requirement", capsize=2, error_kw=dict(lw=0.7, ecolor=S1.INK2), zorder=2)
for i in range(len(groups)):
    ax.text(x[i] - w / 2, mb[i] + sb[i] + 0.4, f"{mb[i]:.1f}", ha="center", va="bottom", fontsize=6.5, color=S1.INK)
    ax.text(x[i] + w / 2, mc[i] + sc[i] + 0.4, f"{mc[i]:.1f}", ha="center", va="bottom", fontsize=6.5, color=S1.INK)
    ax.text(x[i], max(mb[i] + sb[i], mc[i] + sc[i]) + 2.6, f"+{mc[i] - mb[i]:.1f} pp", ha="center", fontsize=7, fontweight="bold", color=S1.BLUE)
ax.set_xticks(x); ax.set_xticklabels([n for _, n in groups], fontsize=7); ax.set_ylabel("Pass@1 (%)"); ax.set_ylim(0, 27); S1.grid_y(ax)
ax.legend(loc="upper left", fontsize=6.8)
S1.save(f, OUT, "fig8a_pass1_original_vs_pca")

# ---------- Fig. 8b: discordant outcomes per run (pooled) ----------
imp, reg, ps = [], [], []
for r in (1, 2, 3):
    b01 = sum((not R[(r, t)][1][i]) and R[(r, t)][2][i] for t, _ in T for i in R[(r, t)][0])
    b10 = sum(R[(r, t)][1][i] and not R[(r, t)][2][i] for t, _ in T for i in R[(r, t)][0])
    imp.append(b01); reg.append(b10); ps.append(mcnemar(b01, b10))
f, ax = plt.subplots(figsize=(3.4, 2.8)); x = np.arange(3); w = 0.36
ax.bar(x - w / 2, imp, w, color=GREEN, label="Improved (fail → pass)", zorder=2)
ax.bar(x + w / 2, reg, w, color=RED, label="Regressed (pass → fail)", zorder=2)
for i in range(3):
    ax.text(x[i] - w / 2, imp[i] + 0.6, str(imp[i]), ha="center", fontsize=7); ax.text(x[i] + w / 2, reg[i] + 0.6, str(reg[i]), ha="center", fontsize=7)
    ax.text(x[i], max(imp[i], reg[i]) + 4.5, f"McNemar\n{pfmt(ps[i])}", ha="center", fontsize=6.3, color=S1.INK2)
ax.set_xticks(x); ax.set_xticklabels([f"Run {r}" for r in (1, 2, 3)]); ax.set_ylabel("Model–task pairs (of 463)"); ax.set_ylim(0, max(imp) + 14); S1.grid_y(ax)
ax.legend(loc="upper center", ncol=2, fontsize=6.3, bbox_to_anchor=(0.5, 1.13), handlelength=1, columnspacing=1)
S1.save(f, OUT, "fig8b_discordant_outcomes_mcnemar")

# ---------- Fig. 9a: external-factor failure rate per model (mean over 3 runs) ----------
def fail_rate(r, tracks, sel):
    b = [not R[(r, t)][1][i] for t in tracks for i in R[(r, t)][0] if sel(t, i)]
    c = [not R[(r, t)][2][i] for t in tracks for i in R[(r, t)][0] if sel(t, i)]
    return 100 * np.mean(b), 100 * np.mean(c), len(b)
amb = lambda t, i: ndet.get((t, i), 0) > 0
fb, fc = [], []
for t, _ in groups:
    tracks = [x for x, _ in T] if t == "pooled" else [t]
    v = [fail_rate(r, tracks, amb) for r in (1, 2, 3)]
    fb.append(np.mean([a for a, _, _ in v])); fc.append(np.mean([b for _, b, _ in v]))
f, ax = plt.subplots(figsize=(4.6, 2.8)); x = np.arange(len(groups)); w = 0.36
ax.bar(x - w / 2, fb, w, color=GREY, label="Original requirement", zorder=2); ax.bar(x + w / 2, fc, w, color=S1.BLUE, label="PCA-clarified requirement", zorder=2)
for i in range(len(groups)):
    ax.text(x[i] - w / 2, fb[i] + 0.8, f"{fb[i]:.1f}", ha="center", fontsize=6.3); ax.text(x[i] + w / 2, fc[i] + 0.8, f"{fc[i]:.1f}", ha="center", fontsize=6.3)
ax.set_xticks(x); ax.set_xticklabels([n for _, n in groups], fontsize=7); ax.set_ylabel("Failure rate on detected-ambiguous tasks (%)", fontsize=7)
ax.set_ylim(0, 112); S1.grid_y(ax); ax.legend(loc="upper center", ncol=2, fontsize=6.6, bbox_to_anchor=(0.5, 1.12))
S1.save(f, OUT, "fig9a_external_failure_by_model")

# ---------- Fig. 9b: failure rate by detected ambiguity type (pooled, mean over 3 runs) ----------
tb, tc, tn = [], [], []
for k, _ in TYPES:
    sel = lambda t, i, k=k: k in types_of.get((t, i), set())
    v = [fail_rate(r, [x for x, _ in T], sel) for r in (1, 2, 3)]
    tb.append(np.mean([a for a, _, _ in v])); tc.append(np.mean([b for _, b, _ in v])); tn.append(v[0][2])
f, ax = plt.subplots(figsize=(4.6, 2.8)); x = np.arange(4)
ax.bar(x - w / 2, tb, w, color=GREY, label="Original requirement", zorder=2); ax.bar(x + w / 2, tc, w, color=S1.BLUE, label="PCA-clarified requirement", zorder=2)
for i in range(4):
    ax.text(x[i] - w / 2, tb[i] + 0.8, f"{tb[i]:.1f}", ha="center", fontsize=6.3); ax.text(x[i] + w / 2, tc[i] + 0.8, f"{tc[i]:.1f}", ha="center", fontsize=6.3)
ax.set_xticks(x); ax.set_xticklabels([f"{n}\n(n = {m})" for (_, n), m in zip(TYPES, tn)], fontsize=7)
ax.set_ylabel("Failure rate (%)"); ax.set_ylim(0, 112); S1.grid_y(ax); ax.legend(loc="upper center", ncol=2, fontsize=6.6, bbox_to_anchor=(0.5, 1.12))
S1.save(f, OUT, "fig9b_failure_by_ambiguity_type")

# ---------- Fig. 10: component ablation (run 1, pooled) ----------
CONDS = [("baseline", "Original requirement"), ("selfclar", "Generic self-clarification"), ("qa_only", "Clarification only"),
         ("ctx_only", "Repository context only"), ("nodet", "PCA without detector"), ("pca", "Full PCA"), ("oracle", "PCA with oracle answers")]
have = [(c, n) for c, n in CONDS if all(os.path.exists(os.path.join(HZ, f"{c}_{t}.jsonl_out.jsonl")) for t, _ in T)]
base = {t: L(f"baseline_{t}") for t, _ in T}
vals = []
for c, n in have:
    d = {t: L(f"{c}_{t}") for t, _ in T}
    bb = [base[t][i] for t, _ in T for i in base[t] if i in d[t]]; cc = [d[t][i] for t, _ in T for i in base[t] if i in d[t]]
    b01 = sum((not x) and y for x, y in zip(bb, cc)); b10 = sum(x and not y for x, y in zip(bb, cc))
    vals.append((c, n, 100 * np.mean(cc), mcnemar(b01, b10)))
f, ax = plt.subplots(figsize=(4.8, 0.42 * len(vals) + 0.6)); y = np.arange(len(vals))[::-1]
b0 = vals[0][2]
for yy, (c, n, v, p) in zip(y, vals):
    col = S1.BLUE if c == "pca" else (S1.RAMP[2] if c == "oracle" else GREY)
    ax.barh(yy, v, 0.62, color=col, zorder=2)
    lab = f"{v:.1f}" if c == "baseline" else f"{v:.1f}  (+{v - b0:.1f} pp, {pfmt(p)})"
    ax.text(v + 0.3, yy, lab, va="center", fontsize=6.6, fontweight="bold" if c == "pca" else "normal")
ax.axvline(b0, color=S1.INK2, lw=0.7, ls=(0, (3, 2)), zorder=1)
ax.set_yticks(y); ax.set_yticklabels([n for _, n, _, _ in vals], fontsize=7.2); ax.set_xlabel("Pass@1 (%), pooled over three models")
ax.set_xlim(0, 30); ax.xaxis.grid(True, color=S1.GRID, lw=0.6); ax.set_axisbelow(True)
S1.save(f, OUT, "fig10_component_ablation")

# ---------- Fig. 11: controlled ambiguity recovery on HumanEval ----------
H = json.load(open(os.path.join(ROOT, "data", "humaneval_exp3_results.json"), encoding="utf-8"))
rows = [(n, H["summary"][k]) for k, n in TYPES] + [("Pooled", H["pooled"])]
f, ax = plt.subplots(figsize=(5.0, 2.8)); x = np.arange(len(rows)); w = 0.26
for j, (key, lab, col) in enumerate([("clean", "Clean", GREY), ("ambiguous", "Ambiguity injected", S1.ORANGE), ("clarified", "Clarified", S1.BLUE)]):
    vs = [r[key] for _, r in rows]; xs = x + (j - 1) * w
    ax.bar(xs, vs, w, color=col, label=lab, zorder=2)
    for xx, vv in zip(xs, vs):
        ax.text(xx, vv + 0.8, f"{vv:.1f}", ha="center", fontsize=5.8)
ax.set_xticks(x); ax.set_xticklabels([n for n, _ in rows], fontsize=7.2); ax.set_ylabel("Pass@1 (%)"); ax.set_ylim(0, 92); S1.grid_y(ax)
ax.legend(loc="upper center", ncol=3, fontsize=6.6, bbox_to_anchor=(0.5, 1.12))
S1.save(f, OUT, "fig11_humaneval_ambiguity_recovery")

S = dict(fig8a={n: dict(baseline=f"{a:.2f}+-{b:.2f}", pca=f"{c:.2f}+-{d:.2f}") for (_, n), a, b, c, d in zip(groups, mb, sb, mc, sc)},
         fig8b=dict(improved=imp, regressed=reg, p=ps), fig9a={n: [round(a, 1), round(b, 1)] for (_, n), a, b in zip(groups, fb, fc)},
         fig9b={n: [round(a, 1), round(b, 1), m] for (_, n), a, b, m in zip(TYPES, tb, tc, tn)}, fig10=[(n, round(v, 2), p) for _, n, v, p in vals],
         fig11={n: [round(r["clean"], 1), round(r["ambiguous"], 1), round(r["clarified"], 1)] for n, r in rows})
json.dump(S, open(os.path.join(OUT, "figs_8_11_numbers.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
sys.stdout.reconfigure(encoding="utf-8"); print(json.dumps(S, indent=1, ensure_ascii=False))
