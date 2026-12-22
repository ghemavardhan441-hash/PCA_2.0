"""Check that every Stage 1 input is present and is the exact file used for the paper.
Run this first; it takes a few seconds and needs no GPU."""
import json, os, sys
from common import *

ok = True


def report(good, msg):
    global ok
    ok &= bool(good)
    print(f"{'OK  ' if good else 'FAIL'} {msg}")


paper = json.load(open("stage1/paper_values.json"))

# 1. Files present
for p in [ANNOTATIONS, AUGMENTED, CHECKPOINT]:
    report(os.path.exists(p), f"found {p}")
if not os.path.exists(CHECKPOINT):
    print("     -> run: python stage1/download_checkpoint.py   (or copy the file to", CHECKPOINT + ")")
if not ok:
    sys.exit(1)

# 2. Checkpoint is byte-identical to the one behind the paper
h = sha256(CHECKPOINT)
report(h == CHECKPOINT_SHA256, f"checkpoint SHA-256 {h[:16]}... (expected {CHECKPOINT_SHA256[:16]}...)")

# 3. Labelled corpus matches the paper (Section 4.2 / Table 3)
df = load_annotations(ANNOTATIONS)
print("     annotation columns:", list(df.columns))
c = paper["corpus"]
report(len(df) == c["n_samples"], f"{len(df)} labelled prompts (paper: {c['n_samples']})")
for col, name in zip(LABEL_COLS, LABEL_NAMES):
    n = int(df[col].sum())
    report(n == c["positives"][name], f"{name} positives {n} (paper: {c['positives'][name]})")
n_any = int((df[LABEL_COLS].sum(axis=1) > 0).sum())
report(n_any == c["n_with_any_ambiguity"], f"prompts with >=1 ambiguity {n_any} (paper: {c['n_with_any_ambiguity']})")

# 4. Split reproduces
tr, va, te = split_original(df)
s = paper["split"]
report((len(tr), len(va), len(te)) == (s["train"], s["val"], s["test"]),
       f"split train/val/test = {len(tr)}/{len(va)}/{len(te)} (expected {s['train']}/{s['val']}/{s['test']})")
tp = {n: int(te[c_].sum()) for c_, n in zip(LABEL_COLS, LABEL_NAMES)}
report(tp == s["test_positives"], f"test positives {tp}")

# 5. Augmented training data
aug = json.load(open(AUGMENTED))
report(len(aug) == 530, f"{len(aug)} synthetic training prompts (expected 530)")

print("\nALL INPUTS OK" if ok else "\nSOME INPUTS DIFFER - fix these before running the next steps")
sys.exit(0 if ok else 1)
