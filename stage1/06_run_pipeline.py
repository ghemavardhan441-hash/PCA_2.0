"""Stage 1 ranking and cascade over all 798 prompts (paper Sections 3.3.2, 5.2-5.3, Table 6, Figure 6):
detection -> priority ranking rank(t) = 0.6*s_t + 0.4*sum I(t->t') -> top-k (k=3) -> cascade collapse.
The pipeline class, the k-comparison and the alpha/beta sweep follow the original stage1_priority_ranking.py.
Writes outputs/stage1/stage1_full_results.json, stage1_per_prompt.csv and fig6_ranking_cascade.png."""
import json, argparse, os
import numpy as np, pandas as pd, torch
from tqdm import tqdm
from transformers import AutoTokenizer
from common import *

class Stage1AmbiguityPipeline:
    r"""
    Complete Stage 1: Ambiguity Detection + Priority Ranking + Top-k + Cascade

    Step 1: Detect ambiguities
        s_t = f_θ(P, t) ∈ [0, 1]
        A(P) = {t ∈ T : s_t ≥ τ_t}

    Step 2: Priority ranking
        rank(t) = α·s_t + β·Σ_{t'∈A(P)\{t}} I(t → t')

    Step 3: Top-k selection
        A_k(P) = {t_1, t_2, ..., t_k} ⊆ R

    Step 4: Cascade collapse (applied during resolution)
        s_t'(i) = s_t'(i-1) · (1 - I(t_i → t'))
        If s_t'(i) < τ_t', remove t' from queue
    """

    def __init__(self, model, tokenizer, influence_matrix,
                 thresholds, alpha=0.6, beta=0.4, device="cpu"):
        self.model = model
        self.tokenizer = tokenizer
        self.influence_matrix = influence_matrix  # 4x4 normalized
        self.thresholds = thresholds  # per-label τ
        self.alpha = alpha
        self.beta = beta
        self.device = device
        self.amb_keys = ["func", "param", "dep", "ctx"]
        self.amb_names = ["Functional", "Parametric", "Dependency", "Contextual"]

    def get_scores(self, prompt_text):
        """Step 1a: Get raw probability scores s_t for each ambiguity type."""
        encoding = self.tokenizer(
            prompt_text, truncation=True, max_length=MAX_LEN,
            padding="max_length", return_tensors="pt"
        )
        ids = encoding["input_ids"].to(self.device)
        mask = encoding["attention_mask"].to(self.device)

        with torch.no_grad():
            probs = self.model.predict_proba(ids, mask).cpu().numpy()[0]

        return {key: float(probs[i]) for i, key in enumerate(self.amb_keys)}

    def detect(self, scores):
        """Step 1b: Threshold scores to get detected set A(P)."""
        detected = {}
        for i, key in enumerate(self.amb_keys):
            if scores[key] >= self.thresholds[i]:
                detected[key] = scores[key]
        return detected

    def compute_cascading_influence(self, key, detected_keys):
        r"""Compute Σ_{t'∈A(P)\{t}} I(t → t') for a given type t."""
        i = self.amb_keys.index(key)
        total_influence = 0.0
        for other_key in detected_keys:
            if other_key != key:
                j = self.amb_keys.index(other_key)
                total_influence += self.influence_matrix[i][j]
        return total_influence

    def rank_ambiguities(self, detected):
        """
        Step 2: Priority ranking
        rank(t) = α·s_t + β·Σ I(t → t')

        Higher rank = resolve first (most impactful)
        """
        if not detected:
            return []

        detected_keys = list(detected.keys())
        rankings = []

        for key in detected_keys:
            s_t = detected[key]  # classifier confidence
            cascade_influence = self.compute_cascading_influence(key, detected_keys)

            rank_score = self.alpha * s_t + self.beta * cascade_influence

            rankings.append({
                "type": key,
                "name": self.amb_names[self.amb_keys.index(key)],
                "s_t": s_t,
                "cascade_influence": cascade_influence,
                "rank_score": rank_score
            })

        # Sort descending by rank score
        rankings.sort(key=lambda x: x["rank_score"], reverse=True)

        # Assign rank positions
        for pos, r in enumerate(rankings):
            r["rank_position"] = pos + 1

        return rankings

    def select_top_k(self, rankings, k=3):
        """Step 3: Select top-k ambiguities from ranked list."""
        return rankings[:k]

    def simulate_cascade(self, rankings, k=3):
        """
        Step 4: Cascade collapse simulation

        After resolving t_i, update remaining scores:
            s_t'(i) = s_t'(i-1) · (1 - I(t_i → t'))

        If s_t'(i) < τ_t', remove t' — it's implicitly resolved.

        Returns: resolution_order with cascade effects
        """
        selected = self.select_top_k(rankings, k)

        if not selected:
            return {"resolution_order": [], "cascaded_out": [], "final_queue": []}

        # Working copies of scores
        current_scores = {r["type"]: r["s_t"] for r in selected}
        resolution_order = []
        cascaded_out = []
        remaining = list(current_scores.keys())

        step = 0
        while remaining and step < k:
            # Pick the highest-ranked remaining type
            current_type = remaining[0]
            current_score = current_scores[current_type]

            resolution_order.append({
                "step": step + 1,
                "resolving": current_type,
                "resolving_name": self.amb_names[self.amb_keys.index(current_type)],
                "score_at_resolution": current_score
            })

            remaining.remove(current_type)

            # Apply cascade: update scores of remaining types
            newly_collapsed = []
            for other_type in remaining[:]:  # iterate copy
                i = self.amb_keys.index(current_type)
                j = self.amb_keys.index(other_type)
                influence = self.influence_matrix[i][j]

                # s_t'(i) = s_t'(i-1) · (1 - I(t_i → t'))
                old_score = current_scores[other_type]
                new_score = old_score * (1 - influence)
                current_scores[other_type] = new_score

                threshold_j = self.thresholds[self.amb_keys.index(other_type)]

                # Check if collapsed below threshold
                if new_score < threshold_j:
                    remaining.remove(other_type)
                    newly_collapsed.append({
                        "type": other_type,
                        "name": self.amb_names[self.amb_keys.index(other_type)],
                        "old_score": old_score,
                        "new_score": new_score,
                        "threshold": threshold_j,
                        "collapsed_after_resolving": current_type
                    })

            cascaded_out.extend(newly_collapsed)

            if newly_collapsed:
                resolution_order[-1]["cascade_collapses"] = [
                    f"{c['name']} ({c['old_score']:.4f} → {c['new_score']:.4f} < τ={c['threshold']:.2f})"
                    for c in newly_collapsed
                ]

            step += 1

        return {
            "resolution_order": resolution_order,
            "cascaded_out": cascaded_out,
            "final_queue_length": len(resolution_order),
            "questions_saved_by_cascade": len(cascaded_out)
        }

    def run(self, prompt_text, k=3, verbose=False):
        """
        Complete Stage 1 pipeline on a single prompt.

        Returns full output: scores, detection, ranking, top-k, cascade
        """
        # Step 1: Detection
        scores = self.get_scores(prompt_text)
        detected = self.detect(scores)

        # Step 2: Ranking
        rankings = self.rank_ambiguities(detected)

        # Step 3: Top-k selection
        top_k = self.select_top_k(rankings, k)

        # Step 4: Cascade simulation
        cascade = self.simulate_cascade(rankings, k)

        result = {
            "scores": scores,
            "detected_set_A(P)": list(detected.keys()),
            "num_detected": len(detected),
            "rankings": rankings,
            "top_k_selected": [r["type"] for r in top_k],
            "cascade": cascade,
            "questions_needed": cascade["final_queue_length"],
            "questions_saved": cascade["questions_saved_by_cascade"]
        }

        if verbose:
            self._print_result(prompt_text, result)

        return result

    def _print_result(self, prompt_text, result):
        """Pretty print the Stage 1 output."""
        print("="*70)
        print(f"PROMPT: {prompt_text[:120]}...")
        print("="*70)

        print(f"\n── Step 1: Detection ──")
        for key in self.amb_keys:
            s = result["scores"][key]
            tau = self.thresholds[self.amb_keys.index(key)]
            detected = "✓ DETECTED" if key in result["detected_set_A(P)"] else "✗ not detected"
            print(f"  {self.amb_names[self.amb_keys.index(key)]:>14}: "
                  f"s_t = {s:.4f} (τ = {tau:.2f}) → {detected}")

        print(f"\n── Step 2: Priority Ranking ──")
        print(f"  rank(t) = {self.alpha}·s_t + {self.beta}·Σ I(t→t')")
        for r in result["rankings"]:
            print(f"  #{r['rank_position']} {r['name']:>14}: "
                  f"rank = {r['rank_score']:.4f} "
                  f"(s_t={r['s_t']:.4f}, cascade_inf={r['cascade_influence']:.4f})")

        print(f"\n── Step 3: Top-k Selection (k={len(result['top_k_selected'])}) ──")
        print(f"  Selected: {result['top_k_selected']}")

        print(f"\n── Step 4: Cascade Collapse ──")
        cascade = result["cascade"]
        for step in cascade["resolution_order"]:
            print(f"  Step {step['step']}: Resolve {step['resolving_name']} "
                  f"(score = {step['score_at_resolution']:.4f})")
            if "cascade_collapses" in step:
                for collapse in step["cascade_collapses"]:
                    print(f"    ↳ CASCADE: {collapse}")

        print(f"\n── Summary ──")
        print(f"  Ambiguities detected: {result['num_detected']}")
        print(f"  Questions needed:     {result['questions_needed']}")
        print(f"  Questions saved:      {result['questions_saved']} (by cascade)")
        print()




def summarize(pipe, ranked, ks=(1, 2, 3)):
    out = {}
    for k in ks:
        res = [pipe.simulate_cascade(r, k) for r in ranked if r]
        out[k] = {"questions_needed": sum(len(c["resolution_order"]) for c in res),
                  "questions_saved": sum(len(c["cascaded_out"]) for c in res), "samples": len(res)}
    return out


def plot_fig6(detected, first, kc, total_det, sens, M_raw, path):
    """Redraws the six-panel Figure 6 of the paper (same panels as the original run)."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt, seaborn as sns
    fig, ax = plt.subplots(2, 3, figsize=(22, 12))
    counts = [sum(len(d) == n for d in detected) for n in range(5)]
    ax[0, 0].bar(range(5), counts, color="#3498db", edgecolor="black")
    ax[0, 0].set_title("Distribution of detected ambiguities per sample"); ax[0, 0].set_xlabel("Number of ambiguities detected"); ax[0, 0].set_ylabel("Number of samples")
    names = ["Parametric", "Dependency", "Functional", "Contextual"]
    ax[0, 1].bar(names, [first.count(n) for n in names], color=["#2ecc71", "#3498db", "#e74c3c", "#f39c12"])
    ax[0, 1].set_title("Most frequently ranked #1 (highest priority)"); ax[0, 1].set_ylabel("Count")
    ks = [1, 2, 3]; x = np.arange(3); w = 0.35
    ax[0, 2].bar(x - w / 2, [kc[k]["questions_needed"] for k in ks], w, label="Questions needed", color="#e74c3c")
    ax[0, 2].bar(x + w / 2, [kc[k]["questions_saved"] for k in ks], w, label="Saved by cascade", color="#2ecc71")
    ax[0, 2].set_xticks(x); ax[0, 2].set_xticklabels([f"k={k}" for k in ks]); ax[0, 2].legend(); ax[0, 2].set_title("Top-k: questions needed vs saved")
    after_topk = sum(min(len(d), 3) for d in detected)
    vals = [total_det, after_topk, kc[3]["questions_needed"]]
    ax[1, 0].barh(["Total\ndetected", "After\ntop-k (k=3)", "After\ncascade"], vals, color=["#3498db", "#f39c12", "#2ecc71"])
    for i, v in enumerate(vals): ax[1, 0].text(v, i, f" {v}", va="center", fontweight="bold")
    ax[1, 0].set_title("Pipeline reduction flow"); ax[1, 0].set_xlabel("Number of ambiguities / questions")
    if sens:
        al = [s["alpha"] for s in sens]
        ax[1, 1].plot(al, [s["reduction_pct"] for s in sens], "g-o", label="Cascade reduction %")
        t = ax[1, 1].twinx(); t.plot(al, [s["questions_needed"] for s in sens], "b--s", label="Questions needed")
        ax[1, 1].set_xlabel("alpha (beta = 1 - alpha)"); ax[1, 1].set_ylabel("Cascade reduction %"); t.set_ylabel("Questions needed")
        ax[1, 1].set_title("alpha/beta sensitivity (first 200 prompts)")
    sns.heatmap(M_raw, annot=True, fmt=".3f", cmap="YlOrRd", ax=ax[1, 2],
                xticklabels=["Func", "Param", "Dep", "Ctx"], yticklabels=["Func", "Param", "Dep", "Ctx"])
    ax[1, 2].set_title("Influence matrix I(t -> t')"); ax[1, 2].set_xlabel("Target (influenced)"); ax[1, 2].set_ylabel("Source (resolved)")
    plt.suptitle("Stage 1: detection, ranking and cascade", fontsize=16, fontweight="bold")
    plt.tight_layout(); plt.savefig(path, dpi=300); plt.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", default=ANNOTATIONS, help="xlsx with the 798 prompts in a 'prompt' column")
    ap.add_argument("--model", default=CHECKPOINT)
    ap.add_argument("--influence", default=f"{OUTDIR}/influence_matrix_norm.npy", help="normalised matrix from 05_influence_matrix.py")
    ap.add_argument("--thresholds", type=float, nargs=4, default=REPORTED_THRESHOLDS)
    ap.add_argument("--outdir", default=OUTDIR)
    ap.add_argument("--no-sensitivity", action="store_true", help="skip the alpha/beta sweep")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    prompts = pd.read_excel(a.annotations, engine="openpyxl")["prompt"].astype(str).tolist()
    assert len(prompts) == 798, f"expected 798 prompts, got {len(prompts)}"
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = load_model(a.model)
    M = np.load(a.influence)
    raw_path = os.path.join(os.path.dirname(a.influence), "influence_matrix.npy")
    M_raw = np.load(raw_path) if os.path.exists(raw_path) else M
    pipe = Stage1AmbiguityPipeline(model, tok, M, a.thresholds, alpha=0.6, beta=0.4, device=DEVICE)

    scores = [pipe.get_scores(p) for p in tqdm(prompts, desc="Scoring")]
    detected = [pipe.detect(s) for s in scores]
    ranked = [pipe.rank_ambiguities(d) for d in detected]
    n_amb = sum(bool(d) for d in detected); total_det = sum(len(d) for d in detected)
    first = [r[0]["name"] for r in ranked if r]
    kc = summarize(pipe, ranked)
    summary = {"total_samples": len(prompts), "samples_with_ambiguity": n_amb, "samples_without_ambiguity": len(prompts) - n_amb,
               "total_detected": total_det, "after_topk_k3": sum(min(len(d), 3) for d in detected),
               "total_questions_needed_k3": kc[3]["questions_needed"],
               "total_questions_saved_cascade": kc[3]["questions_saved"], "avg_ambiguities_per_sample": total_det / len(prompts),
               "rank_1_distribution": {n: first.count(n) for n in ["Parametric", "Dependency", "Functional", "Contextual"]},
               "cascade_reduction_rate": 100 * kc[3]["questions_saved"] / total_det}
    result = {"summary": summary, "k_comparison": {str(k): v for k, v in kc.items()},
              "config": {"alpha": 0.6, "beta": 0.4, "k": 3, "thresholds": dict(zip(LABEL_NAMES, a.thresholds))}}

    # alpha/beta sweep exactly as in the original script: first 200 prompts of the xlsx, k=3.
    # Detector scores do not depend on alpha/beta, so they are reused instead of re-scoring.
    sens = []
    if not a.no_sensitivity:
        for alpha in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            p2 = Stage1AmbiguityPipeline(model, tok, M, a.thresholds, alpha=alpha, beta=1.0 - alpha, device=DEVICE)
            res = [p2.simulate_cascade(p2.rank_ambiguities(d), 3) for d in detected[:200]]
            need = sum(len(c["resolution_order"]) for c in res); sav = sum(len(c["cascaded_out"]) for c in res)
            det = sum(len(d) for d in detected[:200])
            sens.append({"alpha": alpha, "beta": 1.0 - alpha, "questions_needed": need, "questions_saved": sav,
                         "detected": det, "reduction_pct": 100 * sav / max(det, 1)})
        result["sensitivity"] = sens

    per_prompt = pd.DataFrame([{"idx": i, **{f"s_{k}": s[k] for k in AMB_KEYS},
                                "detected": ",".join(d.keys()), "ranking": ",".join(r_["type"] for r_ in rk)}
                               for i, (s, d, rk) in enumerate(zip(scores, detected, ranked))])
    per_prompt.to_csv(f"{a.outdir}/stage1_per_prompt.csv", index=False)
    json.dump(result, open(f"{a.outdir}/stage1_full_results.json", "w"), indent=2)
    plot_fig6(detected, first, kc, total_det, sens, M_raw, f"{a.outdir}/fig6_ranking_cascade.png")
    print(json.dumps(summary, indent=2)); print("Saved results, per-prompt CSV and Fig. 6 to", a.outdir)
