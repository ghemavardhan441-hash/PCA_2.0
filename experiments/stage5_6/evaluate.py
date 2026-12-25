"""Stage 6 phase B: Pass@1, external-factor failure rate, exact McNemar, paired bootstrap CI, discordant pairs, ablation.
    python -I experiments/stage5_6/evaluate.py
Reads outputs/stage5/clarified_prompts.json and outputs/stage6/harness/*_out.jsonl; writes verified_runs/final_stage6/.
"""
import json, os, sys
from math import comb
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
HZ = os.path.join(ROOT, "outputs", "stage6", "harness"); OUT = os.path.join(ROOT, "verified_runs", "final_stage6")
TRACKS = ["deepseek", "gpt", "gemini"]
LABEL = {"deepseek": "DeepSeek-V4.1-Flash", "gpt": "GPT-4.1-mini", "gemini": "Gemini-3.5-Flash-Lite"}
CONDS = {"pca": "PCA (repository context + clarification)", "selfclar": "Generic self-clarification (no repository, no Q&A)", "nodet": "PCA without the detector (all types assumed ambiguous)", "ctx_only": "Repository context only", "qa_only": "Clarification only",
         "oracle": "PCA with oracle answers (upper bound)"}


def load(path):
    if not os.path.exists(path):
        return {}
    return {j["_id"]: any(g.get("is_pass") for g in j["generate_results"]) for j in (json.loads(l) for l in open(path, encoding="utf-8") if l.strip())}


def mcnemar(b01, b10):
    n = b01 + b10
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b01, b10) + 1)) / 2 ** n)


def boot(b, c, n=2000, seed=0):
    rng = np.random.default_rng(seed); b, c = np.asarray(b, float), np.asarray(c, float); idx = rng.integers(0, len(b), (n, len(b)))
    d = (c[idx] - b[idx]).mean(1) * 100
    return np.percentile(d, [2.5, 97.5])


def main():
    os.makedirs(OUT, exist_ok=True)
    P = json.load(open(os.path.join(ROOT, "outputs", "stage5", "clarified_prompts.json"), encoding="utf-8"))
    flags = {(p["llm"], p["sample_id"]): p for p in P.values()}
    R = {(c, t): load(os.path.join(HZ, f"{c}_{t}.jsonl_out.jsonl")) for c in ["baseline", *CONDS] for t in TRACKS}
    L = ["# Stage 6: end-to-end results on CoderEval", "",
         "Pass@1 with n = 1 (greedy-like, T = 0.2), CoderEval Docker harness. Paired by (model, task); every condition of a model "
         "uses the same model in the same run.", ""]
    for cond, cname in CONDS.items():
        L += [f"## {cname} vs baseline", "", "| Model | Tasks | Baseline Pass@1 (%) | Condition Pass@1 (%) | Δ (pp) | 95% CI | fail→pass | pass→fail | McNemar p | "
              "External-factor failure rate, baseline → condition (%) |", "|---|---|---|---|---|---|---|---|---|---|"]
        pb, pc, pa_b, pa_c = [], [], [], []
        for t in TRACKS:
            b, c = R[("baseline", t)], R[(cond, t)]
            ids = sorted(set(b) & set(c))
            if not ids:
                L.append(f"| {LABEL[t]} | – | – | – | – | – | – | – | – | – |"); continue
            bb = [b[i] for i in ids]; cc = [c[i] for i in ids]
            amb = [i for i in ids if flags.get((t, i), {}).get("n_detected", 0) > 0]
            fb = 100 * np.mean([not b[i] for i in amb]); fc = 100 * np.mean([not c[i] for i in amb])
            b01 = sum((not x) and y for x, y in zip(bb, cc)); b10 = sum(x and (not y) for x, y in zip(bb, cc)); lo, hi = boot(bb, cc)
            L.append(f"| {LABEL[t]} | {len(ids)} | {100*np.mean(bb):.2f} | {100*np.mean(cc):.2f} | {100*(np.mean(cc)-np.mean(bb)):+.2f} | "
                     f"[{lo:+.1f}, {hi:+.1f}] | {b01} | {b10} | {mcnemar(b01, b10):.2g} | {fb:.1f} → {fc:.1f} |")
            pb += bb; pc += cc; pa_b += [b[i] for i in amb]; pa_c += [c[i] for i in amb]
        if pb:
            b01 = sum((not x) and y for x, y in zip(pb, pc)); b10 = sum(x and (not y) for x, y in zip(pb, pc)); lo, hi = boot(pb, pc)
            L.append(f"| **Pooled** | {len(pb)} | {100*np.mean(pb):.2f} | {100*np.mean(pc):.2f} | {100*(np.mean(pc)-np.mean(pb)):+.2f} | "
                     f"[{lo:+.1f}, {hi:+.1f}] | {b01} | {b10} | {mcnemar(b01, b10):.2g} | "
                     f"{100*np.mean([not x for x in pa_b]):.1f} → {100*np.mean([not x for x in pa_c]):.1f} |")
        L.append("")
    # ablation summary (pooled)
    L += ["## Ablation summary (pooled over the three models)", "", "| Condition | Pass@1 (%) | Δ vs baseline (pp) |", "|---|---|---|"]
    ids_all = [(t, i) for t in TRACKS for i in sorted(set(R[("baseline", t)]) & set.intersection(*[set(R[(c, t)]) for c in CONDS]))]
    if ids_all:
        base = np.mean([R[("baseline", t)][i] for t, i in ids_all]) * 100
        L.append(f"| Baseline (docstring only) | {base:.2f} | – |")
        for c, cname in CONDS.items():
            v = np.mean([R[(c, t)][i] for t, i in ids_all]) * 100; L.append(f"| {cname} | {v:.2f} | {v - base:+.2f} |")
        L.append(f"\n(n = {len(ids_all)} model–task pairs present in every condition)")
    txt = "\n".join(L) + "\n"
    open(os.path.join(OUT, "stage6_results.md"), "w", encoding="utf-8", newline="\n").write(txt)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace"); print(txt)


if __name__ == "__main__":
    main()
