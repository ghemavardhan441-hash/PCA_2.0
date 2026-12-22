"""Learn the directional association (influence) matrix I(t->t') = max(0, P(t'=1|t=1) - P(t'=1|t=0))
on the benchmark TRAIN split only (558 prompts), then normalise by the maximum entry (paper Section 3.3.2, Fig. 6).
Same computation as the original run. No GPU needed."""
import argparse, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--annotations", default=ANNOTATIONS)
ap.add_argument("--outdir", default=OUTDIR)
a = ap.parse_args()
os.makedirs(a.outdir, exist_ok=True)
train, _, _ = split_original(load_annotations(a.annotations))
y = train[LABEL_COLS].values
M = np.zeros((4, 4))
for i in range(4):
    for j in range(4):
        if i == j: continue
        pi = y[y[:, i] == 1, j].mean() if (y[:, i] == 1).any() else 0.0
        pn = y[y[:, i] == 0, j].mean() if (y[:, i] == 0).any() else 0.0
        M[i, j] = max(0, pi - pn)
Mn = M / M.max() if M.max() > 0 else M
print(f"Train size {len(train)} (expected 558)\nraw (rows = resolved type, cols = influenced type; F/P/D/C):\n{np.round(M, 4)}\nnormalised:\n{np.round(Mn, 4)}")
np.save(f"{a.outdir}/influence_matrix.npy", M); np.save(f"{a.outdir}/influence_matrix_norm.npy", Mn)
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
for m, x, t in [(M, ax[0], "raw"), (Mn, ax[1], "normalised, used for ranking")]:
    sns.heatmap(m, annot=True, fmt=".3f", cmap="YlOrRd", xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES, ax=x)
    x.set_title(f"Influence matrix I(t -> t') ({t})"); x.set_xlabel("Target t' (influenced)"); x.set_ylabel("Source t (resolved)")
plt.tight_layout(); plt.savefig(f"{a.outdir}/influence_matrix.png", dpi=300)
print("Saved influence matrix to", a.outdir)
