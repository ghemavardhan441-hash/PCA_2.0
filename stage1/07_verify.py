"""Compare every reproduced Stage 1 number with the value printed in the paper (stage1/paper_values.json).
Each value is rounded to the precision the paper uses before comparing.
Prints OK / DIFF per number and writes outputs/stage1/verification_report.md. Exit code 0 only if all match."""
import json, os, sys, datetime
import numpy as np
from common import *

paper = json.load(open("stage1/paper_values.json"))
rows, ok = [], True


def check(name, got, exp):
    global ok
    good = got == exp
    ok &= good
    rows.append((name, got, exp, good))
    print(f"{'OK  ' if good else 'DIFF'} {name}: got {got} | paper {exp}")


def rounded(d, keys, nd):
    return {k: round(float(d[k]), nd) for k in keys}


# --- Detector (04_evaluate.py) -------------------------------------------------
p = f"{OUTDIR}/detector_metrics.json"
if os.path.exists(p):
    m, pd_ = json.load(open(p)), paper["detector"]
    check("thresholds", m["thresholds"], pd_["thresholds"])
    check("test positives", m["test_positives"], paper["split"]["test_positives"])
    check("confusion [TN,FP,FN,TP]", m["test_confusion_TN_FP_FN_TP"], pd_["confusion_TN_FP_FN_TP"])
    for key, mk in [("f1", "test_f1"), ("recall", "test_recall"), ("roc_auc", "test_roc_auc"), ("average_precision", "test_ap")]:
        nd = pd_[key]["decimals"]
        check(f"{key} ({nd} dp)", rounded(m[mk], LABEL_NAMES, nd), {k: pd_[key][k] for k in LABEL_NAMES})
    check("macro-F1 (3 dp)", round(m["test_macro_f1"], 3), pd_["macro_f1"]["value"])
    print(f"     info: macro-F1 95% bootstrap CI = {[round(x, 3) for x in m['test_macro_f1_ci95']]}")
else:
    print("skip detector checks: run stage1/04_evaluate.py first"); ok = False

# --- Influence matrix (05_influence_matrix.py) ---------------------------------
p = f"{OUTDIR}/influence_matrix.npy"
if os.path.exists(p):
    im = paper["influence_matrix_raw"]
    check("influence matrix raw (3 dp)", np.round(np.load(p), im["decimals"]).tolist(), im["value"])
    ref = np.load(f"{REFDIR}/influence_matrix_norm.npy"); new = np.load(f"{OUTDIR}/influence_matrix_norm.npy")
    check("influence matrix normalised == reference file (1e-9)", bool(np.allclose(new, ref, atol=1e-9)), True)
else:
    print("skip influence checks: run stage1/05_influence_matrix.py first"); ok = False

# --- Ranking and cascade (06_run_pipeline.py) ----------------------------------
p = f"{OUTDIR}/stage1_full_results.json"
if os.path.exists(p):
    r, s, pr = json.load(open(p)), None, paper["ranking_cascade"]
    s = r["summary"]
    check("detected instances", s["total_detected"], pr["detected_instances"])
    check("samples with >=1 detection", s["samples_with_ambiguity"], pr["samples_with_detection"])
    check("after top-k (k=3)", s["after_topk_k3"], pr["after_topk_k3"])
    check("questions after cascade (k=3)", s["total_questions_needed_k3"], pr["questions_after_cascade_k3"])
    check("questions saved (k=3)", s["total_questions_saved_cascade"], pr["questions_saved_k3"])
    check("cascade reduction % (1 dp)", round(s["cascade_reduction_rate"], 1), pr["cascade_reduction_pct"]["value"])
    check("rank-1 distribution", {k: s["rank_1_distribution"][k] for k in LABEL_NAMES}, pr["rank_1_distribution"])
    check("k comparison [needed, saved]", {k: [v["questions_needed"], v["questions_saved"]] for k, v in r["k_comparison"].items()},
          pr["k_comparison"])
    if "sensitivity" in r:
        check("alpha/beta sensitivity", [[round(x["alpha"], 1), x["questions_needed"], x["questions_saved"], x["detected"]]
                                          for x in r["sensitivity"]], pr["sensitivity_first200"]["rows"])
else:
    print("skip ranking checks: run stage1/06_run_pipeline.py first"); ok = False

# --- Report --------------------------------------------------------------------
os.makedirs(OUTDIR, exist_ok=True)
with open(f"{OUTDIR}/verification_report.md", "w") as f:
    f.write(f"# Stage 1 verification report\n\nGenerated {datetime.datetime.now():%Y-%m-%d %H:%M} | device {DEVICE} | "
            f"torch {__import__('torch').__version__} | transformers {__import__('transformers').__version__}\n\n")
    f.write("| Check | Reproduced | Paper | Match |\n|---|---|---|---|\n")
    for n, g, e, good in rows:
        f.write(f"| {n} | `{g}` | `{e}` | {'yes' if good else '**NO**'} |\n")
    f.write(f"\n**Result: {'ALL MATCH' if ok else 'SOME VALUES DIFFER'}**\n")
print(f"\n{'ALL MATCH' if ok else 'SOME VALUES DIFFER'}  (report: {OUTDIR}/verification_report.md)")
sys.exit(0 if ok else 1)
