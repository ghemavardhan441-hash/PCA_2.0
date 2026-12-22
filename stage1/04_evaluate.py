"""Evaluate the detector (paper Section 5.1, Table 5, Figures 3-5).
Tunes one threshold per type on the VALIDATION split (grid 0.15..0.84, step 0.01, max F1),
then reports TEST metrics, 95% bootstrap CIs (2,000 resamples), confusion matrices and ROC/PR curves.
Writes outputs/stage1/detector_metrics.json, test_scores.csv and fig3/fig4/fig5 PNGs."""
import json, argparse, os
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.metrics import (f1_score, classification_report, confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score, roc_curve, precision_recall_curve, average_precision_score)
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--annotations", default=ANNOTATIONS)
ap.add_argument("--model", default=CHECKPOINT)
ap.add_argument("--outdir", default=OUTDIR)
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)

df = load_annotations(a.annotations)
_, val_df, test_df = split_original(df)
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
model = load_model(a.model)


def probs(frame):
    L, P = [], []
    with torch.no_grad():
        for b in DataLoader(AmbiguityDataset(frame, tok), batch_size=BATCH_SIZE, shuffle=False):
            P.append(model.predict_proba(b["input_ids"].to(DEVICE), b["attention_mask"].to(DEVICE)).cpu().numpy())
            L.append(b["labels"].numpy())
    return np.vstack(L), np.vstack(P)


vl, vp = probs(val_df); tl, tp = probs(test_df)
print("Val", vl.shape, "Test", tl.shape, "test positives", tl.sum(0).astype(int).tolist(), "(expected [82, 54, 38, 57])")

taus = []
print("\n=== Thresholds tuned on VALIDATION ===")
for i, n in enumerate(LABEL_NAMES):
    best_f, best_t = 0, 0.5
    for t in np.arange(0.15, 0.85, 0.01):
        f = f1_score(vl[:, i], (vp[:, i] >= t).astype(int), zero_division=0)
        if f > best_f: best_f, best_t = f, t
    taus.append(best_t)
    print(f"{n:<11} tau={best_t:.2f} (val F1 {best_f:.4f})  [paper: {REPORTED_THRESHOLDS[i]}]")

pred = np.stack([(tp[:, i] >= taus[i]).astype(int) for i in range(4)], axis=1)
pred05 = (tp >= 0.5).astype(int)
prec, rec, f1, _ = precision_recall_fscore_support(tl, pred, average=None, zero_division=0)
_, _, f105, _ = precision_recall_fscore_support(tl, pred05, average=None, zero_division=0)
aucs = [roc_auc_score(tl[:, i], tp[:, i]) for i in range(4)]
aps = [average_precision_score(tl[:, i], tp[:, i]) for i in range(4)]
print(f"\n{'Type':<11} {'F1@.5':>7} {'F1@tau':>7} {'P':>7} {'R':>7} {'AUC':>7} {'AP':>7}")
for i, n in enumerate(LABEL_NAMES):
    print(f"{n:<11} {f105[i]:7.4f} {f1[i]:7.4f} {prec[i]:7.4f} {rec[i]:7.4f} {aucs[i]:7.3f} {aps[i]:7.3f}")
print(f"MACRO F1 @tau = {f1.mean():.4f}")
for i, n in enumerate(LABEL_NAMES):
    print(f"\n=== {n} (tau={taus[i]:.2f}) ==="); print(classification_report(tl[:, i], pred[:, i], target_names=[f"No {n}", n], zero_division=0))
cms = {n: confusion_matrix(tl[:, i], pred[:, i], labels=[0, 1]).ravel().tolist() for i, n in enumerate(LABEL_NAMES)}
print("Confusion [TN,FP,FN,TP]:", cms)

np.random.seed(42); nb = 2000; n = len(tl); boots = [[] for _ in range(4)]; ci = {}
for i, name in enumerate(LABEL_NAMES):
    for _ in range(nb):
        idx = np.random.choice(n, n, replace=True)
        boots[i].append(f1_score(tl[idx, i], pred[idx, i], zero_division=0))
    ci[name] = np.percentile(boots[i], [2.5, 97.5]).tolist()
macro = [np.mean([boots[j][k] for j in range(4)]) for k in range(nb)]
mci = np.percentile(macro, [2.5, 97.5]).tolist()
print("95% bootstrap CIs (F1):", {k: [round(x, 4) for x in v] for k, v in ci.items()}, "macro", [round(x, 4) for x in mci])

per = lambda v: dict(zip(LABEL_NAMES, map(float, v)))
json.dump({"thresholds": dict(zip(LABEL_NAMES, [round(float(t), 2) for t in taus])), "tuned_on": "validation",
           "test_precision": per(prec), "test_recall": per(rec), "test_f1": per(f1), "test_f1_at_0.5": per(f105),
           "test_macro_f1": float(f1.mean()), "test_macro_f1_ci95": mci, "test_f1_ci95": ci,
           "test_roc_auc": per(aucs), "test_ap": per(aps), "test_confusion_TN_FP_FN_TP": cms,
           "test_positives": dict(zip(LABEL_NAMES, tl.sum(0).astype(int).tolist())),
           "n_val": len(val_df), "n_test": len(test_df)},
          open(f"{a.outdir}/detector_metrics.json", "w"), indent=2)
sc = pd.DataFrame(tp, columns=[f"s_{k}" for k in AMB_KEYS])
for i, k in enumerate(AMB_KEYS):
    sc[f"y_{k}"] = tl[:, i].astype(int)
sc.insert(0, "prompt", test_df["prompt"].astype(str).values)
sc.to_csv(f"{a.outdir}/test_scores.csv", index=False)

# Figure 3: precision / recall / F1 at the selected thresholds
x = np.arange(4); w = 0.26
fig, axx = plt.subplots(figsize=(9, 4.5))
for off, vals, lab, col in [(-w, prec, "Precision", "#3498db"), (0, rec, "Recall", "#e74c3c"), (w, f1, "F1", "#2ecc71")]:
    bars = axx.bar(x + off, vals, w, label=lab, color=col)
    for b_, v in zip(bars, vals): axx.text(b_.get_x() + b_.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
axx.set_xticks(x); axx.set_xticklabels(LABEL_NAMES); axx.set_ylim(0, 1.1); axx.legend(); axx.grid(alpha=0.3, axis="y")
axx.set_title(f"Detector precision / recall / F1 at validation-tuned thresholds (macro-F1 {f1.mean():.3f})")
plt.tight_layout(); plt.savefig(f"{a.outdir}/fig3_detector_prf1.png", dpi=300); plt.close()

# Figure 4: ROC and PR curves
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
for i, nme in enumerate(LABEL_NAMES):
    fpr, tpr, _ = roc_curve(tl[:, i], tp[:, i]); ax[0].plot(fpr, tpr, label=f"{nme} (AUC={aucs[i]:.3f})")
    p_, r_, _ = precision_recall_curve(tl[:, i], tp[:, i]); ax[1].plot(r_, p_, label=f"{nme} (AP={aps[i]:.3f})")
ax[0].plot([0, 1], [0, 1], "k--"); ax[0].set_title("ROC"); ax[1].set_title("Precision-Recall")
ax[0].set_xlabel("False positive rate"); ax[0].set_ylabel("True positive rate"); ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision")
ax[0].legend(); ax[1].legend()
plt.tight_layout(); plt.savefig(f"{a.outdir}/fig4_roc_pr_curves.png", dpi=300); plt.close()

# Figure 5: confusion matrices
fig, ax = plt.subplots(1, 4, figsize=(20, 4))
for i, (nme, x_) in enumerate(zip(LABEL_NAMES, ax)):
    sns.heatmap(confusion_matrix(tl[:, i], pred[:, i], labels=[0, 1]), annot=True, fmt="d", cmap="Blues", ax=x_,
                xticklabels=["Pred: No", "Pred: Yes"], yticklabels=["True: No", "True: Yes"]); x_.set_title(f"{nme} (tau={taus[i]:.2f})")
plt.tight_layout(); plt.savefig(f"{a.outdir}/fig5_confusion_matrices.png", dpi=300); plt.close()
print("Saved metrics and figures to", a.outdir)
