"""Train the Stage 1 ambiguity detector: 558 benchmark-train prompts + 530 synthetic prompts, 18 epochs.
As in the reported run, the FINAL-epoch weights are saved (no best-epoch selection).
Note: the original run did not fix torch seeds, so retraining gives similar but not bit-identical
weights. To reproduce the reported numbers exactly, use the released checkpoint instead."""
import json, argparse, random
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score
from tqdm import tqdm
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--annotations", default=ANNOTATIONS)
ap.add_argument("--augmented", default=AUGMENTED)
ap.add_argument("--out", default="checkpoints/pca_ambiguity_detector_retrained.pt", help="never overwrites the released checkpoint by default")
ap.add_argument("--epochs", type=int, default=18)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--seed", type=int, default=None, help="optional torch/numpy/random seed (not used in the original run)")
a = ap.parse_args()
if a.seed is not None:
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)

df = load_annotations(a.annotations)
train_orig, val_df, test_df = split_original(df)
df_aug = pd.DataFrame(json.load(open(a.augmented))).rename(
    columns={"func": "func_label", "param": "param_label", "dep": "dep_label", "ctx": "ctx_label"})
df_aug["input_text"] = df_aug["prompt"]
cols = ["input_text"] + LABEL_COLS
train_combined = pd.concat([train_orig[cols], df_aug[cols]], ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)
print(f"Train {len(train_combined)} (orig {len(train_orig)} + aug {len(df_aug)}) | Val {len(val_df)} | Test {len(test_df)}")

tok = AutoTokenizer.from_pretrained(MODEL_NAME)
train_loader = DataLoader(AmbiguityDataset(train_combined, tok), batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(AmbiguityDataset(val_df, tok), batch_size=BATCH_SIZE, shuffle=False)

model = AmbiguityDetector().to(DEVICE)
opt = AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
total = len(train_loader) * a.epochs
sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
crit = nn.BCEWithLogitsLoss()

for ep in range(a.epochs):
    model.train(); tr = 0
    for b in tqdm(train_loader, desc=f"Epoch {ep+1}/{a.epochs}", leave=False):
        ids, mask, y = b["input_ids"].to(DEVICE), b["attention_mask"].to(DEVICE), b["labels"].to(DEVICE)
        opt.zero_grad(); loss = crit(model(ids, mask), y); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); tr += loss.item()
    model.eval(); vl = 0; P, Y = [], []
    with torch.no_grad():
        for b in val_loader:
            ids, mask, y = b["input_ids"].to(DEVICE), b["attention_mask"].to(DEVICE), b["labels"].to(DEVICE)
            lg = model(ids, mask); vl += crit(lg, y).item()
            P.append((torch.sigmoid(lg).cpu().numpy() >= 0.5).astype(int)); Y.append(y.cpu().numpy())
    f1 = f1_score(np.vstack(Y), np.vstack(P), average="macro", zero_division=0)
    print(f"Epoch {ep+1}/{a.epochs} | TrL:{tr/len(train_loader):.4f} VlL:{vl/len(val_loader):.4f} VlF1:{f1:.4f}")

torch.save(model.state_dict(), a.out)
print("Saved", a.out)
