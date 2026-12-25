"""Copy every paper figure (PNG, 300 dpi) into one submission folder with paper numbering and a README.
    python -I experiments/paper_figures/collect_submission_figures.py <out_dir>
"""
import os, shutil, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
V = os.path.join(ROOT, "verified_runs")
F = [  # (output name, source, caption, script)
    ("Fig01_pca_workflow_example.png", "paper_figures/fig1_pca_workflow_example_original.png",
     "Illustrative PCA workflow (conceptual example; contains no results, unchanged from the submitted version).", "drawn by hand (original artwork)"),
    ("Fig02_pca_overview.png", "paper_figures/fig2_pca_overview.png",
     "Overview of the Proactive Clarification Agent (detector = fine-tuned UniXcoder; target masked during retrieval).", "experiments/paper_figures/make_fig2_overview.py"),
    ("Fig03_detector_prf_by_type.png", "final_stage1/figures/fig3_detector_prf_by_type.png",
     "Precision, recall and F1 of the ambiguity detector per type (out-of-fold, 301 prompts).", "experiments/stage1_relabel/make_stage1_figures.py"),
    ("Fig04_detector_roc_pr.png", "final_stage1/figures/fig4_detector_roc_pr.png",
     "ROC and precision-recall curves per ambiguity type.", "experiments/stage1_relabel/make_stage1_figures.py"),
    ("Fig05_detector_confusion.png", "final_stage1/figures/fig5_detector_confusion.png",
     "Confusion matrices per ambiguity type at the validation-selected thresholds.", "experiments/stage1_relabel/make_stage1_figures.py"),
    ("Fig06_priority_cascade.png", "final_stage1/figures/fig6_priority_cascade.png",
     "Priority ranking and cascade analysis (779 requirement instances): distribution, top priority, top-k, queue, alpha sensitivity, influence matrix.", "experiments/stage1_relabel/make_stage1_figures.py"),
    ("Fig07a_repository_resolution.png", "final_stage2/figures/fig7a_repository_resolution.png",
     "(a) Repository-supported vs unresolved ambiguities per type (theta = 0.45, target masked).", "experiments/stage2/stage2_report.py"),
    ("Fig07b_question_bertscore.png", "final_stage3/figures/fig7b_question_bertscore.png",
     "(b) BERTScore of generated clarification questions against reference questions.", "experiments/stage3/stage3_bertscore.py"),
    ("Fig08a_pass1_original_vs_pca.png", "paper_figures/fig8a_pass1_original_vs_pca.png",
     "(a) Pass@1 under original and PCA-clarified requirements (mean +- SD over 3 independent runs).", "experiments/paper_figures/make_figs_8_11.py"),
    ("Fig08b_discordant_outcomes_mcnemar.png", "paper_figures/fig8b_discordant_outcomes_mcnemar.png",
     "(b) Discordant outcomes used by the exact McNemar test, per run (pooled, 463 pairs).", "experiments/paper_figures/make_figs_8_11.py"),
    ("Fig09a_external_failure_by_model.png", "paper_figures/fig9a_external_failure_by_model.png",
     "(a) External-factor failure rate (failures among detected-ambiguous tasks) per model, mean of 3 runs.", "experiments/paper_figures/make_figs_8_11.py"),
    ("Fig09b_failure_by_ambiguity_type.png", "paper_figures/fig9b_failure_by_ambiguity_type.png",
     "(b) Failure rate by detected ambiguity type, pooled, mean of 3 runs.", "experiments/paper_figures/make_figs_8_11.py"),
    ("Fig10_component_ablation.png", "paper_figures/fig10_component_ablation.png",
     "Component ablation (run 1, pooled over three models, 463 pairs).", "experiments/paper_figures/make_figs_8_11.py"),
    ("Fig11_humaneval_ambiguity_recovery.png", "paper_figures/fig11_humaneval_ambiguity_recovery.png",
     "Controlled ambiguity degradation and recovery on HumanEval (60 problems per type, all four types and pooled).", "experiments/paper_figures/make_figs_8_11.py"),
]
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
lines = ["PCA paper figures (PNG, 300 dpi). Vector PDFs of the same figures are in PCA_2.O/verified_runs.", ""]
for name, src, cap, script in F:
    shutil.copyfile(os.path.join(V, src), os.path.join(out, name))
    lines += [f"{name}", f"  {cap}", f"  source: {script}", ""]
open(os.path.join(out, "README.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(lines))
print(len(F), "figures copied to", out)
