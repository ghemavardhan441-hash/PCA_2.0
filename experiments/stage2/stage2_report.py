"""Stage 2 report: Table 6, Fig. 7a, threshold sensitivity, and a 50-snippet human relevance sheet.

    python -I experiments/stage2/stage2_report.py
Reads outputs/stage2/stage2_instances.csv + stage2_resolved_snippets.json; writes verified_runs/final_stage2/.
"""
import json, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "experiments", "stage1_relabel"))
import make_stage1_figures as S1  # shared style + palette

K = ["func", "param", "dep", "ctx"]; NAMES = S1.NAMES
THETA = 0.45


def main():
    src = os.path.join(ROOT, "outputs", "stage2")
    out = os.path.join(ROOT, "verified_runs", "final_stage2"); fig = os.path.join(out, "figures"); os.makedirs(fig, exist_ok=True)
    R = pd.read_csv(os.path.join(src, "stage2_instances.csv"))
    S = json.load(open(os.path.join(src, "stage2_resolved_snippets.json"), encoding="utf-8"))
    leak = json.load(open(os.path.join(src, "leak_check.json")))
    ann = pd.read_excel(os.path.join(ROOT, "data", "annotations_LABELED.xlsx"))
    n = len(R); res = int(R.resolved.sum())
    L = ["# Stage 2 results (repository context localization and resolution)", "",
         f"Population: {len(S)} CoderEval requirement instances ({R.row.nunique()} with at least one detected ambiguity; {R.sample_id.nunique()} tasks), {n} detected ambiguity instances.",
         f"Target function masked from the repository index for its own task; injected snippets revealing the target: {leak['leaks_after_masking']}.",
         f"Without masking, the top-ranked chunk would have been the target function itself for {leak['unmasked_top_is_target']} of {leak['indexed']} "
         f"indexed instances ({100 * leak['unmasked_top_is_target'] / leak['indexed']:.1f}%).",
         f"Instances whose repository is not in the index: {int((R.indexed == 0).sum())} (counted as unresolved).", "",
         "## Table 6. Repository-based ambiguity resolution across ambiguity types", "",
         "| Ambiguity type | Detected | Repository-supported (%) | Unresolved (%) | Median similarity |", "|---|---|---|---|---|"]
    for j, k in enumerate(K):
        g = R[R.type == k]
        L.append(f"| {NAMES[j]} | {len(g)} | {100 * g.resolved.mean():.1f} | {100 * (1 - g.resolved.mean()):.1f} | {g.sim.median():.3f} |")
    L += [f"| **All** | **{n}** | **{100 * res / n:.1f}** ({res:,}) | **{100 * (1 - res / n):.1f}** ({n - res:,}) | {R.sim.median():.3f} |", "",
          "## Threshold sensitivity (share repository-supported)", "", "| θ | " + " | ".join(NAMES) + " | All | All, if the target were NOT masked |",
          "|---|---|---|---|---|---|---|"]
    th = np.round(np.arange(0.30, 0.71, 0.05), 2); curves = {k: [] for k in K + ["all", "unmasked"]}
    for t in th:
        row = [f"{100 * (R[R.type == k].sim >= t).mean():.1f}" for k in K]
        for k in K:
            curves[k].append(100 * (R[R.type == k].sim >= t).mean())
        curves["all"].append(100 * (R.sim >= t).mean()); curves["unmasked"].append(100 * (R.sim_unmasked >= t).mean())
        L.append(f"| {t:.2f} | " + " | ".join(row) + f" | {curves['all'][-1]:.1f} | {curves['unmasked'][-1]:.1f} |")
    L += ["", "Rows per requirement: " + str(pd.Series([len(o['A_res']) for o in S.values()]).value_counts().sort_index().to_dict())
          + " repository-supported types per requirement instance."]

    # Fig. 7a: outcome by type (100% bars, supported vs unresolved)
    plt.rcParams.update({"font.family": "Arial"})
    f, ax = plt.subplots(figsize=(3.5, 2.3))
    sup = [100 * R[R.type == k].resolved.mean() for k in K]; cnt = [int((R.type == k).sum()) for k in K]
    y = np.arange(4)[::-1]
    ax.barh(y, sup, 0.58, color=S1.BLUE, label="Repository-supported", zorder=2)
    ax.barh(y, [100 - s for s in sup], 0.58, left=[s + 0.6 for s in sup], color=S1.ORANGE, label="Unresolved", zorder=2)
    for yi, s in zip(y, sup):
        ax.text(s - 1.5, yi, f"{s:.1f}%", ha="right", va="center", color="white", fontsize=7, fontweight="bold")
        ax.text(100.6 - 1.5, yi, f"{100 - s:.1f}%", ha="right", va="center", color="white", fontsize=7, fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels([f"{nm}\n(n = {c})" for nm, c in zip(NAMES, cnt)], fontsize=7)
    ax.set_xlim(0, 101); ax.set_xlabel("Detected ambiguity instances (%)")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.45, 1.18), handlelength=1)
    ax.xaxis.grid(True, color=S1.GRID, lw=0.6); ax.set_axisbelow(True)
    S1.save(f, fig, "fig7a_repository_resolution")

    # Supplementary: threshold sensitivity
    f, ax = plt.subplots(figsize=(3.5, 2.4))
    ax.plot(th, curves["all"], color=S1.BLUE, lw=1.8, marker="o", ms=3.5, label="Target masked (this study)")
    ax.plot(th, curves["unmasked"], color=S1.ORANGE, lw=1.4, ls=(0, (4, 2)), marker="s", ms=3, label="Target not masked")
    ax.axvline(THETA, color=S1.AXIS, lw=0.8); ax.text(THETA + 0.006, 95, f"θ = {THETA}", fontsize=7, color=S1.INK2)
    ax.set_xlabel("Resolution threshold θ"); ax.set_ylabel("Repository-supported (%)"); ax.set_ylim(0, 102)
    ax.grid(True, color=S1.GRID, lw=0.5); ax.set_axisbelow(True); ax.legend(loc="lower left", fontsize=6.8)
    S1.save(f, fig, "figS_stage2_threshold_sensitivity")

    # 50-snippet human relevance sheet (stratified by type; blinded: no similarity shown)
    sup_rows = []
    for key, o in S.items():
        for k, e in o["A_res"].items():
            sup_rows.append(dict(row=int(key), type=k, file=e["snippet_file"], snippet=e["snippet_code"], sim=e["max_similarity"]))
    P = pd.DataFrame(sup_rows).drop_duplicates(["row", "type"])
    P["prompt"] = P.row.map(lambda i: str(ann.loc[i, "prompt"]))
    P = P.drop_duplicates(["prompt", "type"])
    pick = pd.concat([g.sample(min(len(g), 13), random_state=7) for _, g in P.groupby("type")]).sample(frac=1, random_state=7).head(50)
    pick = pick.reset_index(drop=True); pick.insert(0, "item", [f"H{i + 1:02d}" for i in range(len(pick))])
    q = {"func": "Does the snippet show what the code should do (the behaviour)?", "param": "Does the snippet clarify what the inputs mean (type, format, unit)?",
         "dep": "Does the snippet show which existing function/class/module to use and how to call it?",
         "ctx": "Does the snippet give the project-specific knowledge the requirement needs?"}
    sheet = pick.assign(ambiguity=pick.type.map(dict(zip(K, NAMES))), question=pick.type.map(q), relevant_yes_no="", note="")[
        ["item", "ambiguity", "question", "prompt", "file", "snippet", "relevant_yes_no", "note"]]
    with pd.ExcelWriter(os.path.join(out, "stage2_human_relevance_sheet.xlsx")) as xw:
        pd.DataFrame({"instructions": [
            "For each row, read the requirement (prompt) and the retrieved repository snippet.",
            "Answer the question in column C: does this snippet supply the missing information for that ambiguity type?",
            "Write yes or no in column G (relevant_yes_no). Optional comment in column H.",
            "Do not look up anything else; judge only from the prompt and the snippet."]}).to_excel(xw, sheet_name="README", index=False)
        sheet.to_excel(xw, sheet_name="items", index=False)
    pick[["item", "row", "type", "sim"]].to_csv(os.path.join(out, "stage2_human_relevance_key_DO_NOT_SEND.csv"), index=False)
    L += ["", f"Human relevance sheet: {len(sheet)} repository-supported snippets, stratified by type "
          f"({sheet.ambiguity.value_counts().to_dict()}), similarity hidden."]
    open(os.path.join(out, "stage2_results.md"), "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace"); print("\n".join(L))


if __name__ == "__main__":
    main()
