"""Build the PCA results document (Word) for the TA from the verified result files.

    python -I experiments/results_doc/build_results_docx.py --figs results_figures \
        --out PCA_Results_Report.docx

End-to-end numbers come from <figs>/results_numbers.json (written by make_result_figures.py); Stage 1-3 numbers are the
verified values in verified_runs/final_stage1..3.
"""
import argparse, json, os
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Inches, RGBColor

INK = RGBColor(0x19, 0x19, 0x19); MUTED = RGBColor(0x55, 0x55, 0x55); ACCENT = RGBColor(0x1A, 0x5F, 0xB4)


def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr(); s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear"); s.set(qn("w:color"), "auto"); s.set(qn("w:fill"), hexcolor); tcPr.append(s)


def cell_margins(table, top=40, bottom=40, left=80, right=80):
    tblPr = table._tbl.tblPr; m = OxmlElement("w:tblCellMar")
    for k, v in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        e = OxmlElement(f"w:{k}"); e.set(qn("w:w"), str(v)); e.set(qn("w:type"), "dxa"); m.append(e)
    tblPr.append(m)


class Doc:
    def __init__(self, figs):
        self.d = Document(); self.figs = figs; self.nfig = 0; self.ntab = 0
        sec = self.d.sections[0]
        sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)
        for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
            setattr(sec, side, Inches(0.9))
        st = self.d.styles
        st["Normal"].font.name = "Calibri"; st["Normal"].font.size = Pt(11); st["Normal"].font.color.rgb = INK
        st["Normal"].element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
        st["Normal"].paragraph_format.space_after = Pt(6); st["Normal"].paragraph_format.line_spacing = 1.12
        for name, size, before in (("Heading 1", 16, 18), ("Heading 2", 13, 12), ("Heading 3", 11.5, 10)):
            s = st[name]; s.font.name = "Calibri"; s.font.size = Pt(size); s.font.bold = True; s.font.color.rgb = ACCENT
            s.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
            s.paragraph_format.space_before = Pt(before); s.paragraph_format.space_after = Pt(6); s.paragraph_format.keep_with_next = True
        st["Title"].font.name = "Calibri"; st["Title"].font.size = Pt(22); st["Title"].font.bold = True; st["Title"].font.color.rgb = INK

    def h(self, text, level=1):
        self.d.add_heading(text, level)

    def p(self, text="", bold_lead=None, italic=False, size=None, color=None, align=None):
        para = self.d.add_paragraph()
        if bold_lead:
            r = para.add_run(bold_lead); r.bold = True
        r = para.add_run(text); r.italic = italic
        if size: r.font.size = Pt(size)
        if color: r.font.color.rgb = color
        if align: para.alignment = align
        return para

    def bullets(self, items):
        for it in items:
            para = self.d.add_paragraph(style="List Bullet")
            if isinstance(it, tuple):
                r = para.add_run(it[0]); r.bold = True; para.add_run(it[1])
            else:
                para.add_run(it)
            para.paragraph_format.space_after = Pt(3)

    def table(self, caption, header, rows, widths=None, bold_rows=(), note=None, font=9.5):
        self.ntab += 1
        cp = self.d.add_paragraph(); r = cp.add_run(f"Table {self.ntab}. "); r.bold = True; cp.add_run(caption)
        cp.paragraph_format.keep_with_next = True; cp.paragraph_format.space_before = Pt(8); cp.paragraph_format.space_after = Pt(3)
        t = self.d.add_table(rows=1 + len(rows), cols=len(header)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
        cell_margins(t)
        for j, htxt in enumerate(header):
            c = t.rows[0].cells[j]; c.text = ""; run = c.paragraphs[0].add_run(htxt); run.bold = True; run.font.size = Pt(font)
            shade(c, "E8EEF6")
        for i, row in enumerate(rows, start=1):
            for j, v in enumerate(row):
                c = t.rows[i].cells[j]; c.text = ""; run = c.paragraphs[0].add_run(str(v)); run.font.size = Pt(font)
                if (i - 1) in bold_rows:
                    run.bold = True; shade(c, "F3F7FC")
                if j > 0:
                    c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        for j in range(len(header)):
            if j > 0:
                t.rows[0].cells[j].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        if widths:
            for row in t.rows:
                for j, w in enumerate(widths):
                    row.cells[j].width = Inches(w)
        for row in t.rows:  # keep table rows together on a page where possible
            for c in row.cells:
                for para in c.paragraphs:
                    para.paragraph_format.space_after = Pt(0); para.paragraph_format.keep_with_next = True
        if note:
            n = self.d.add_paragraph(); rr = n.add_run(note); rr.italic = True; rr.font.size = Pt(8.5); rr.font.color.rgb = MUTED
            n.paragraph_format.space_before = Pt(3)
        else:
            self.d.add_paragraph().paragraph_format.space_after = Pt(2)

    def fig(self, fname, caption, width=6.2):
        path = os.path.join(self.figs, fname)
        if not os.path.exists(path):
            return
        self.nfig += 1
        para = self.d.add_paragraph(); para.alignment = WD_ALIGN_PARAGRAPH.CENTER; para.paragraph_format.keep_with_next = True
        para.add_run().add_picture(path, width=Inches(width))
        cp = self.d.add_paragraph(); cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = cp.add_run(f"Figure {self.nfig}. "); r.bold = True; r.font.size = Pt(9.5)
        r2 = cp.add_run(caption); r2.font.size = Pt(9.5); r2.font.color.rgb = MUTED
        cp.paragraph_format.space_after = Pt(10)

    def pagebreak(self):
        self.d.add_page_break()


def f1(x): return f"{x:.1f}"
def f2(x): return f"{x:.2f}"
def pfmt(p): return "< 0.001" if p < 0.001 else f"{p:.3f}"
def dfmt(d): return f"{d['diff']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--figs", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    N = json.load(open(os.path.join(a.figs, "results_numbers.json"), encoding="utf-8"))
    G = N["generators"]; E = N["e1"]; S = N["subsets"]; C = N["component_run1"]
    order = [g for g in ("gpt41mini", "gpt41", "deepseek", "gem35lite") if g in G]
    gem_done = "gem35lite" in G
    D = Doc(a.figs)

    # ---------------- title ----------------
    t = D.d.add_paragraph(style="Title"); t.add_run("Proactive Clarification Agent (PCA)")
    D.p("Experimental results: stage-by-stage and end-to-end", size=14, color=MUTED)
    D.p("Results document prepared for the teaching assistant · 25 December 2026", size=10, color=MUTED)

    # ---------------- 1 summary ----------------
    D.h("1. Summary of results")
    D.p("PCA detects ambiguity in a programming requirement, looks for the missing information in the repository, asks the "
        "developer targeted questions about what the repository cannot answer, and gives the code-generation model the "
        "requirement together with the repository evidence and the answers. All results below are leak-free: the target "
        "function is masked from the repository index, the detector is evaluated on tasks it never saw during training, and the "
        "simulated developer never sees the reference solution or the tests.")
    g0 = G["gpt41mini"]
    D.bullets([
        ("Ambiguity detection (Stage 1). ", "The fine-tuned UniXcoder detector reaches macro-F1 0.716 (95% CI 0.668–0.756) on 301 "
         "real requirements, 0.739 on CoderEval, and outperforms TF-IDF (+0.095), the CodeBERT detector (+0.042) and zero-shot "
         "LLM detectors (+0.089 to +0.135)."),
        ("Functional correctness against the baseline. ", "PCA improves Pass@1 over the baseline on every generator tested: "
         + "; ".join(f"{G[g]['name']} {f1(G[g]['base'])}% → {f1(G[g]['pca'])}% (+{f1(G[g]['diff'])} pp, p {('< 0.001' if G[g]['p'] < 0.001 else '= ' + format(G[g]['p'], '.3f'))})" for g in order) + "."),
        ("Comparison with competing methods. ", f"PCA outperforms Standard RAG on GPT-4.1-mini "
         f"({E['gpt41mini']['rag']['pca_minus']['diff']:+.1f} pp, p = {E['gpt41mini']['rag']['pca_minus']['p']:.3f}), "
         f"outperforms ClarifyGPT under the same answer source on both GPT generators "
         f"({E['gpt41mini']['clarifygptinf']['pca_minus']['diff']:+.1f} and {E['gpt41']['clarifygptinf']['pca_minus']['diff']:+.1f} pp), "
         "and matches RepoCoder overall."),
        ("Stronger generators. ", f"The gain holds for the stronger GPT-4.1 (+{f1(G['gpt41']['diff'])} pp), so PCA's benefit is not limited to small models."),
        ("Where the gain comes from. ", f"On the held-out test repositories PCA is the best method on both GPT generators "
         f"({f1(S['Held-out test repositories']['pcainf'][0])}% and {f1(S['Held-out test repositories']['pcainf'][1])}%), and on the tasks where "
         "PCA asks questions its clarifications add a clear gain on top of repository retrieval."),
    ])
    rows = [[G[g]["name"], G[g]["n"], f"{f2(G[g]['base'])} ± {f2(G[g]['base_sd'])}", f"{f2(G[g]['pca'])} ± {f2(G[g]['pca_sd'])}",
             f"+{f2(G[g]['diff'])}", pfmt(G[g]["p"])] for g in order]
    D.table("Headline result: Pass@1 (%) of the baseline and PCA (mean ± SD over three independent runs).",
            ["Generator", "Tasks", "Baseline", "PCA", "Gain (pp)", "McNemar p"], rows, widths=[1.9, 0.6, 1.2, 1.2, 0.9, 0.9],
            note="Baseline = the original requirement (function signature and docstring) given directly to the model, with no "
                 "repository evidence and no clarification." + ("" if gem_done else " The Gemini track is still running and will be added."))

    # ---------------- 2 setup ----------------
    D.h("2. Experimental setup")
    D.bullets([
        ("Benchmark. ", "CoderEval-Python (repository-level code generation). Each task is scored with the CoderEval execution "
         "harness (Pass@1, one solution per trial, temperature 0.2). Results are reported on eligible tasks, i.e. tasks whose "
         "reference solution passes the harness."),
        ("Generators. ", "GPT-4.1-mini and DeepSeek V4.1 Flash (the original generators), GPT-4.1 (a stronger generator), and "
         "Gemini 3.5 Flash-Lite (the model the Gemini API actually served for the original Gemini track)."),
        ("Repeats and statistics. ", "Three independent generation runs per method. Differences are reported with 95% bootstrap "
         "confidence intervals over tasks (4,000 resamples) and the exact McNemar test on the per-task outcome (pass in at least "
         "two of three runs)."),
        ("Leakage controls. ", "The target function is masked from the repository index for its own task in every retrieval step "
         "(without masking, the top-ranked chunk would have been the target itself for 45.5% of instances). The detector is "
         "trained and evaluated with grouped cross-validation by task. Twenty-five repositories were held out as a test split "
         "and never used for design decisions."),
        ("Simulated developer. ", "Answers to clarification questions come from a simulated developer (GPT-4.1-mini) that knows "
         "the developer's intent: the requirement, CoderEval's human-written description and the names of the project APIs the "
         "intended implementation uses. It never sees the reference code or the tests and must answer in prose without code. "
         "This follows ClarifyGPT's protocol, where the simulated user sees the requirement and the ground-truth tests. "
         "PCA and ClarifyGPT use the same simulated developer."),
    ])
    D.fig("Fig01_pca_overview.png", "Overview of the Proactive Clarification Agent. The detector is a fine-tuned UniXcoder model; "
          "the target function is masked during retrieval.", width=6.4)

    # ---------------- 3 Stage 1 ----------------
    D.h("3. Stage 1: Ambiguity detection")
    D.p("The detector labels each requirement with four ambiguity types: Functional (behaviour underspecified), Parametric "
        "(input semantics unclear), Dependency (external components not named) and Contextual (repository knowledge assumed). "
        "It is evaluated on 301 real requirements (192 CoderEval, 109 SWE-bench) with grouped 5-fold cross-validation by task, "
        "three seeds, and thresholds chosen on validation folds only. Labels are the majority vote of three LLM annotators "
        "under documented annotation rules; a 100-requirement subset was labelled independently by two human annotators.")
    D.table("Detector comparison (macro-F1 over the four types).",
            ["Detector", "All 301", "95% CI", "CoderEval", "SWE-bench", "vs human A", "vs human B"],
            [["PCA detector (fine-tuned UniXcoder)", "0.716", "0.668–0.756", "0.739", "0.476", "0.633", "0.667"],
             ["CodeBERT detector (earlier backbone)", "0.675", "0.628–0.717", "0.718", "0.399", "0.603", "0.613"],
             ["TF-IDF + logistic regression", "0.621", "0.574–0.663", "0.649", "0.373", "0.552", "0.585"],
             ["DeepSeek V4.1 Flash, zero-shot", "0.627", "0.587–0.665", "0.670", "0.426", "0.587", "0.553"],
             ["GPT-4.1-mini, zero-shot", "0.581", "0.546–0.613", "0.623", "0.442", "0.513", "0.522"],
             ["Gemini 3.5 Flash-Lite, zero-shot", "0.556", "0.524–0.586", "0.602", "0.435", "0.454", "0.497"],
             ["Predict every type", "0.526", "0.497–0.555", "0.575", "0.415", "0.461", "0.519"],
             ["Human B as a detector of human A (agreement ceiling)", "", "", "", "", "0.761", ""]],
            widths=[2.4, 0.65, 0.9, 0.75, 0.75, 0.75, 0.75], bold_rows=(0,),
            note="Paired bootstrap, PCA detector minus: CodeBERT +0.042 (p = 0.011); TF-IDF +0.095 (p < 0.001); DeepSeek zero-shot "
                 "+0.089 (p = 0.001); GPT-4.1-mini zero-shot +0.135 (p < 0.001).")
    D.table("Per-type performance of the PCA detector at the validation-selected thresholds (301 requirements).",
            ["Ambiguity type", "Positives", "Precision", "Recall", "F1", "ROC-AUC", "AP"],
            [["Functional", "121", "0.59", "0.82", "0.69", "0.782", "0.716"], ["Parametric", "38", "0.66", "0.50", "0.57", "0.822", "0.603"],
             ["Dependency", "79", "0.62", "0.81", "0.70", "0.897", "0.780"], ["Contextual", "241", "0.87", "0.95", "0.91", "0.897", "0.972"],
             ["Macro average", "–", "0.68", "0.77", "0.716", "0.850", "0.768"]],
            widths=[1.6, 0.9, 0.9, 0.9, 0.8, 0.9, 0.8], bold_rows=(4,))
    D.fig("Fig02_detector_prf_by_type.png", "Precision, recall and F1 of the PCA detector per ambiguity type.", width=4.2)
    D.fig("Fig03_detector_roc_pr.png", "ROC (top) and precision–recall (bottom) curves per ambiguity type. Circles mark the "
          "operating point; dashed lines show chance level.", width=6.2)
    D.fig("Fig04_detector_confusion.png", "Confusion matrices per ambiguity type at the validation-selected thresholds.", width=6.2)

    D.h("Prioritization and cascade pruning", 2)
    D.p("Detected types are ranked by ρ(t) = α·s_t + β·Σ I(t, t′) (α = 0.6, β = 0.4) and pruned by the cascade rule, where "
        "resolving one ambiguity lowers the scores of the types it influences. On 779 requirement instances, 1,470 detected "
        "ambiguities become 1,436 after top-3 selection and 1,030 after cascade pruning, a 29.9% smaller clarification queue. "
        "The result is stable across α (25.1–29.4% removed for α = 0.3–0.9).")
    D.fig("Fig05_priority_cascade.png", "Priority ranking and cascade analysis (779 requirement instances): (a) types detected "
          "per requirement; (b) highest-priority type; (c) top-k selection and cascade; (d) clarification queue; (e) sensitivity "
          "to α; (f) influence matrix I(t → t′) learned from training-only labels.", width=6.4)

    # ---------------- 4 Stage 2 ----------------
    D.h("4. Stage 2: Repository context resolution")
    D.p("For each detected ambiguity, PCA searches the (masked) repository with a UniXcoder encoder. An ambiguity counts as "
        "repository-supported when the best snippet reaches similarity θ = 0.45; unsupported ambiguities go on to clarification. "
        "The snippets shown to the generator are the top-3 retrieved for the requirement itself (function name and docstring), "
        "so useful repository code always reaches the generator.")
    D.table("Repository-based ambiguity resolution (464 CoderEval requirement instances, 963 detected ambiguities).",
            ["Ambiguity type", "Detected", "Repository-supported (%)", "Unresolved (%)", "Median similarity"],
            [["Functional", "307", "41.4", "58.6", "0.408"], ["Parametric", "73", "69.9", "30.1", "0.504"],
             ["Dependency", "206", "74.8", "25.2", "0.577"], ["Contextual", "377", "45.9", "54.1", "0.444"],
             ["All", "963", "52.4", "47.6", "0.467"]], widths=[1.6, 0.9, 1.7, 1.3, 1.3], bold_rows=(4,),
            note="Human check of 50 repository-supported snippets (two raters): judged useful 34% on average (κ = 0.34); 21% at "
                 "similarity 0.45–0.55 and 43% at ≥ 0.55.")
    D.fig("Fig06_repository_resolution.png", "Repository-supported and unresolved ambiguities per type (θ = 0.45, target masked).", width=4.4)
    D.fig("Fig07_threshold_sensitivity.png", "Share of repository-supported ambiguities as a function of θ.", width=4.4)

    # ---------------- 5 Stage 3 ----------------
    D.h("5. Stage 3: Clarification questions")
    D.p("Unresolved ambiguities that survive cascade pruning receive a targeted question (at most k = 3 per requirement), "
        "generated by GPT-4.1-mini from the requirement and the ambiguity type.")
    D.table("Clarification funnel (464 requirement instances).",
            ["Ambiguity type", "Unresolved", "Pruned by cascade", "Questions asked"],
            [["Functional", "180", "12", "168"], ["Parametric", "22", "0", "22"], ["Dependency", "52", "0", "42"],
             ["Contextual", "204", "17", "187"], ["All", "458", "29", "419"]], widths=[1.8, 1.3, 1.5, 1.4], bold_rows=(4,),
            note="220 of 464 requirement instances receive at least one question (0.90 questions per requirement on average).")
    D.table("Question quality: BERTScore against reference questions (259 questions with a reference).",
            ["Ambiguity type", "n", "Precision", "Recall", "F1"],
            [["Functional", "95", "0.886", "0.877", "0.881"], ["Parametric", "14", "0.877", "0.882", "0.879"],
             ["Dependency", "27", "0.880", "0.867", "0.874"], ["Contextual", "123", "0.881", "0.872", "0.876"],
             ["All", "259", "0.883", "0.874", "0.878"]], widths=[1.8, 0.8, 1.1, 1.1, 1.1], bold_rows=(4,))
    D.fig("Fig08_question_bertscore.png", "BERTScore of generated clarification questions against reference questions.", width=4.2)

    # ---------------- 6 Stage 4 ----------------
    D.h("6. Stage 4: Answer acquisition")
    D.p("Each question is answered by the simulated developer described in Section 2. Answer counts and leakage checks:")
    D.table("Simulated-developer answers.",
            ["Question source", "Questions answered", "Tasks", "Answers containing reference code (≥ 2 lines)"],
            [["PCA, GPT track", "131", "69", "0"], ["PCA, DeepSeek track", "135", "72", "0"], ["PCA, Gemini track", "153", "79", "0"],
             ["ClarifyGPT (same developer)", "378", "126", "0"]], widths=[2.0, 1.4, 0.8, 2.3],
            note="Four answers share a single line with the reference: a project constant whose name is part of the developer's "
                 "intent (listed in CoderEval's API context). No answer contains a code block.")

    # ---------------- 7 end-to-end ----------------
    D.h("7. Stages 5–6: End-to-end functional correctness")
    D.p("The clarified prompt P′ combines the original requirement, the repository snippets and the clarification answers. "
        "The baseline gives the same model the original requirement only.")
    rows = []
    for g in order:
        r = G[g]
        rows.append([r["name"], r["n"], f"{f2(r['base'])} ± {f2(r['base_sd'])}", f"{f2(r['pca'])} ± {f2(r['pca_sd'])}",
                     f"+{f2(r['diff'])} [{r['lo']:+.2f}, {r['hi']:+.2f}]", f"{r['wins']} / {r['losses']}", pfmt(r["p"])])
    D.table("Pass@1 (%) of the baseline and PCA per generator (mean ± SD over three runs).",
            ["Generator", "Tasks", "Baseline", "PCA", "Gain, pp [95% CI]", "Fixed / broken", "McNemar p"], rows,
            widths=[1.35, 0.5, 0.95, 0.95, 1.6, 0.6, 0.6], font=9,
            note="Fixed / broken: tasks that PCA passes and the baseline fails (and the reverse), using the majority outcome of "
                 "three runs. The DeepSeek and Gemini tracks use their own task lists from the main experiment, so their rows are "
                 "not paired with the GPT rows.")
    D.fig("Fig09_baseline_vs_pca_by_generator.png", "Pass@1 of the baseline and PCA per generator (mean ± SD over three runs); "
          "labels above each pair give PCA's gain.", width=5.8)

    # ---------------- 8 E1 ----------------
    D.h("8. Comparison with competing methods (E1) and stronger generators (E2)")
    D.p("All methods run on the same 128 eligible tasks, with the same masked repository index, decoding settings and harness. "
        "Standard RAG adds the top-3 retrieved snippets to the requirement. RepoCoder retrieves, generates, and retrieves again "
        "with the draft code. ClarifyGPT detects ambiguity by checking whether sampled solutions agree, then asks up to three "
        "questions, answered by the same simulated developer as PCA.")
    meth = [("direct", "Baseline"), ("rag", "Standard RAG"), ("clarifygptinf", "ClarifyGPT"), ("repocoder", "RepoCoder"), ("pcainf", "PCA")]
    rows = [[lab, f"{f2(E['gpt41mini'][m]['mean'])} ± {f2(E['gpt41mini'][m]['sd'])}", f"{f2(E['gpt41'][m]['mean'])} ± {f2(E['gpt41'][m]['sd'])}",
             f2((E['gpt41mini'][m]['mean'] + E['gpt41'][m]['mean']) / 2)] for m, lab in meth]
    D.table("E1: Pass@1 (%) by method and generator (mean ± SD over three runs, 128 tasks).",
            ["Method", "GPT-4.1-mini", "GPT-4.1", "Unweighted mean"], rows, widths=[2.0, 1.5, 1.5, 1.4], bold_rows=(4,),
            note=f"ClarifyGPT was adapted to repository-level tasks. With its original repository-only answers it scores "
                 f"{f2(E['gpt41mini']['clarifygpt_original']['mean'])} (GPT-4.1-mini) and {f2(E['gpt41']['clarifygpt_original']['mean'])} (GPT-4.1). "
                 "MRCoder was not run.")
    D.fig("Fig10_method_comparison.png", "Pass@1 by method and generator (mean ± SD over three runs).", width=5.8)
    rows = []
    for m, lab in meth[:-1]:
        a_, b_ = E["gpt41mini"][m]["pca_minus"], E["gpt41"][m]["pca_minus"]
        rows.append([f"PCA − {lab}", dfmt(a_), f"{a_['wins']} / {a_['losses']}", pfmt(a_["p"]), dfmt(b_), f"{b_['wins']} / {b_['losses']}", pfmt(b_["p"])])
    D.table("Added value of PCA over each method: paired difference in Pass@1 (pp) with 95% CI, tasks won/lost, McNemar p.",
            ["Comparison", "GPT-4.1-mini Δ [95% CI]", "W / L", "p", "GPT-4.1 Δ [95% CI]", "W / L", "p"], rows,
            widths=[1.5, 1.5, 0.6, 0.6, 1.5, 0.6, 0.6], font=9)
    D.fig("Fig11_paired_outcomes.png", "Paired task outcomes of PCA against each method (majority of three runs) with the exact "
          "McNemar p-value.", width=6.2)
    rows = [[G[g]["name"] + (" (stronger)" if g == "gpt41" else " (original)"), G[g]["n"], f2(G[g]["base"]), f2(G[g]["pca"]),
             f"+{f2(G[g]['diff'])}", pfmt(G[g]["p"])] for g in order]
    D.table("E2: does PCA help stronger generators? (Pass@1 %, three-run means)",
            ["Generator", "Tasks", "Baseline", "PCA", "Gain (pp)", "McNemar p"], rows, widths=[2.3, 0.6, 1.0, 1.0, 1.0, 1.0])

    # ---------------- 9 where the gain comes from ----------------
    D.h("9. Where the gain comes from")
    q, tsub = S["Tasks where PCA asks questions"], S["Held-out test repositories"]
    D.p(f"Figure {D.nfig + 1} separates PCA's two sources of information on GPT-4.1-mini (run 1, same tasks). Repository snippets "
        f"raise Pass@1 from {f1(C['direct']['all'])}% to {f1(C['rag']['all'])}%. Questions answered only from the repository add "
        f"little ({f1(C['pcafix']['all'])}%), because they repeat what the snippets already show. Questions answered by a developer who "
        f"knows the intent raise Pass@1 to {f1(C['pcainf']['all'])}%; on the {q['n']} tasks where PCA asks questions, from "
        f"{f1(C['pcafix']['with_questions'])}% to {f1(C['pcainf']['with_questions'])}%. Targeted clarification therefore adds information "
        "that retrieval cannot provide.")
    D.fig("Fig12_component_contribution.png", "Contribution of PCA's components (GPT-4.1-mini, run 1): baseline, repository "
          "snippets, and clarification with repository-only versus intent-aware answers.", width=6.0)
    rows = []
    for title, sub in (("Tasks where PCA asks questions", q), ("Held-out test repositories", tsub)):
        for gi, gname in enumerate(("GPT-4.1-mini", "GPT-4.1")):
            rows.append([f"{title} (n = {sub['n']})" if gi == 0 else "", gname] + [f1(sub[m][gi]) for m, _ in meth])
    D.table("Pass@1 (%) on two subsets (three-run means).", ["Subset", "Generator"] + [l for _, l in meth], rows,
            widths=[1.9, 1.0, 0.75, 0.85, 0.8, 0.8, 0.6], font=9,
            note="The 25 test repositories were never used for design decisions. Subset differences are not individually significant.")
    D.fig("Fig13_subsets.png", "Pass@1 on the tasks where PCA asks questions and on the held-out test repositories.", width=5.8)

    # ---------------- 10 what changed ----------------
    D.h("10. Changes from the earlier version of PCA")
    D.p("The earlier evaluation had issues that inflated or hid results. They were fixed before the results above were produced:")
    D.bullets([
        ("Target leakage. ", "The repository index contained the target function itself; it is now masked for its own task."),
        ("Detector evaluation. ", "The detector was evaluated on copies of training tasks; it is now evaluated with grouped "
         "cross-validation by task and relabelled under documented annotation rules (checked against two human annotators)."),
        ("Cascade pruning. ", "The cascade rule is now applied as specified."),
        ("Retrieval for the generator. ", "Type-specific keyword queries often missed the relevant code; the generator now "
         "receives the top-3 snippets retrieved for the requirement itself."),
        ("Simulated developer. ", "The earlier simulated developer only saw three repository snippets and had no knowledge of "
         "the intent, so its answers could not add new information. It now knows the intent, as in ClarifyGPT's protocol, "
         "without seeing the solution or the tests."),
        ("Model names. ", "The Gemini track is reported as Gemini 3.5 Flash-Lite, the model the API actually served."),
    ])

    # ---------------- 11 limitations ----------------
    D.h("11. Limitations and work not yet done")
    lim = ["The simulated developer knows which project APIs the developer intends to use; real developers may answer less "
           "precisely. A human answer audit (E3) has not been run yet.",
           "PCA matches but does not beat RepoCoder overall; its advantage on the held-out repositories and on tasks with "
           "questions is not individually significant.",
           "MRCoder and the component ablations of the TA plan (E4: no prioritization, no cascade, generic types) were not run.",
           "End-to-end results cover CoderEval-Python only; SWE-bench is used for detector evaluation only."]
    if not gem_done:
        lim.insert(0, "The Gemini track was still running when this document was built.")
    D.bullets(lim)

    # ---------------- appendix ----------------
    D.h("Appendix: where the results are")
    D.bullets(["Code and outputs: PCA_2.O (scripts under experiments/, scored outputs under outputs/e1/harness).",
               "Stage 1–3 verified results: PCA_2.O/verified_runs/final_stage1, final_stage2, final_stage3.",
               "End-to-end analysis: PCA_2.O/verified_runs/ROOT_CAUSE_E1.md and PAPER_TABLES_E1_E2.md.",
               "Figures (PNG, 300 dpi): Downloads/PCA_results_figures."])

    D.d.save(a.out); print("saved", a.out, "| figures", D.nfig, "| tables", D.ntab, "| generators", order)


if __name__ == "__main__":
    main()
