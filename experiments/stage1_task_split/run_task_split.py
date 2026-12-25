"""Stage 1 side experiment: detector accuracy with a TASK-LEVEL split.

Why: the released split (stage1/common.py: split_original) splits the 798 rows at random.
The corpus holds up to three copies of the same task (one per CoT source folder), so most
test prompts also occur, word for word, in training. Here every copy of a task is kept in
the same split, so the test set contains only tasks the model never saw.

Everything else follows the released protocol (stage1/03_train.py and 04_evaluate.py):
  - same 798 labelled rows and the same 530 synthetic prompts (training only)
  - CodeBERT + 2-layer head, max_len 512, batch 16, AdamW lr 2e-5, wd 0.01,
    10% linear warm-up, 18 epochs, final-epoch weights
  - one threshold per type tuned on VALIDATION (grid 0.15..0.84), metrics on TEST,
    95% bootstrap CI (2,000 resamples)

What is different:
  - 70/15/15 split by task group (StratifiedGroupKFold, 20 folds: 14 train / 3 val / 3 test)
  - torch / numpy seeds are fixed, and several seeds can be run to show the spread

This experiment never touches the released files. It writes only to
  outputs/stage1_task_split/        (metrics, split, report)
  checkpoints/stage1_task_split/    (one checkpoint per seed, optional)

Run (Colab T4, about 12 minutes per seed):
  python experiments/stage1_task_split/run_task_split.py --seeds 42 43 44
  python experiments/stage1_task_split/run_task_split.py --split-only     # split + leakage check, no GPU
"""
import argparse, hashlib, json, os, random, re, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "stage1"))
from common import *   # noqa: E402,F401  (also moves the working directory to the repo root)

import numpy as np, pandas as pd, torch, torch.nn as nn   # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold   # noqa: E402
from sklearn.metrics import (f1_score, precision_recall_fscore_support, confusion_matrix,   # noqa: E402
                             roc_auc_score, average_precision_score)

OUT = "outputs/stage1_task_split"
# The frozen split. StratifiedGroupKFold shuffles differently across scikit-learn versions, so the
# split made with the pinned version (requirements.txt) is saved here and reused when present.
SPLIT_FILE = "data/stage1_task_split.csv"
CKPT_DIR = "checkpoints/stage1_task_split"
N_FOLDS, VAL_FOLDS, TEST_FOLDS = 20, 3, 3

# Numbers reported in the paper for the released (row-level) split, for the comparison table.
PAPER = {"macro_f1": 0.766, "f1": [0.85, 0.77, 0.68, 0.76],
         "roc_auc": [0.801, 0.843, 0.829, 0.820], "ap": [0.848, 0.755, 0.724, 0.785]}


# ──────────────────────────────────────────────────────────────────────────────
# 1. Task groups and the split
# ──────────────────────────────────────────────────────────────────────────────
def norm(text):
    return re.sub(r"\s+", " ", str(text)).strip()


def task_groups(df):
    """Rows sharing a CoderEval sample_id, a SWE-bench issue title or an identical prompt
    belong to one task. Connected rows are merged (union-find), so a task cannot be split."""
    parent = list(range(len(df)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        parent[find(i)] = find(j)

    keys = {}
    for i, r in enumerate(df.itertuples(index=False)):
        ks = [("prompt", norm(r.prompt))]
        if isinstance(r.sample_id, str) and r.sample_id.strip():
            ks.append(("sample_id", r.sample_id.strip()))
        if r.source_dataset != "coderEval" and isinstance(r.name, str) and r.name.strip():
            ks.append(("issue", norm(r.name)))
        for k in ks:
            if k in keys:
                union(i, keys[k])
            else:
                keys[k] = i
    roots = [find(i) for i in range(len(df))]
    ids = {r: n for n, r in enumerate(dict.fromkeys(roots))}
    return np.array([ids[r] for r in roots])


def split_by_task(df, seed=SEED):
    groups = task_groups(df)
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    fold = np.empty(len(df), dtype=int)
    for k, (_, idx) in enumerate(sgkf.split(df, df["label_combo"], groups)):
        fold[idx] = k
    part = np.where(fold < TEST_FOLDS, "test", np.where(fold < TEST_FOLDS + VAL_FOLDS, "val", "train"))
    return groups, part


def overlap_stats(df, part, groups):
    """How much of val/test is already in train: same task, or the exact same prompt text."""
    p = df["prompt"].map(norm).values
    tr_p, tr_g = set(p[part == "train"]), set(groups[part == "train"])
    res = {}
    for s in ("val", "test"):
        m = part == s
        res[s] = {"rows": int(m.sum()),
                  "tasks": int(len(set(groups[m]))),
                  "rows_whose_task_is_in_train": int(np.isin(groups[m], list(tr_g)).sum()),
                  "rows_whose_prompt_text_is_in_train": int(sum(x in tr_p for x in p[m]))}
    res["train"] = {"rows": int((part == "train").sum()), "tasks": int(len(tr_g))}
    return res


# ──────────────────────────────────────────────────────────────────────────────
# 2. Train and evaluate (same procedure as stage1/03_train.py and 04_evaluate.py)
# ──────────────────────────────────────────────────────────────────────────────
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def train(train_df, val_df, seed, epochs, lr, log):
    from torch.utils.data import DataLoader
    from torch.optim import AdamW
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    tl = DataLoader(AmbiguityDataset(train_df, tok), batch_size=BATCH_SIZE, shuffle=True)
    vl = DataLoader(AmbiguityDataset(val_df, tok), batch_size=BATCH_SIZE, shuffle=False)
    model = AmbiguityDetector().to(DEVICE)
    opt = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = len(tl) * epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    crit = nn.BCEWithLogitsLoss()
    for ep in range(epochs):
        model.train(); t0 = time.time(); trl = 0
        for b in tl:
            ids, m, y = b["input_ids"].to(DEVICE), b["attention_mask"].to(DEVICE), b["labels"].to(DEVICE)
            opt.zero_grad(); loss = crit(model(ids, m), y); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); trl += loss.item()
        model.eval(); P, Y = [], []
        with torch.no_grad():
            for b in vl:
                P.append((model.predict_proba(b["input_ids"].to(DEVICE), b["attention_mask"].to(DEVICE)).cpu().numpy() >= 0.5).astype(int))
                Y.append(b["labels"].numpy())
        f1 = f1_score(np.vstack(Y), np.vstack(P), average="macro", zero_division=0)
        log(f"  seed {seed} epoch {ep+1:2d}/{epochs} | train loss {trl/len(tl):.4f} | val macro-F1@0.5 {f1:.4f} | {time.time()-t0:.0f}s")
    return model, tok


def scores(model, tok, frame):
    from torch.utils.data import DataLoader
    L, P = [], []
    with torch.no_grad():
        for b in DataLoader(AmbiguityDataset(frame, tok), batch_size=BATCH_SIZE, shuffle=False):
            P.append(model.predict_proba(b["input_ids"].to(DEVICE), b["attention_mask"].to(DEVICE)).cpu().numpy())
            L.append(b["labels"].numpy())
    return np.vstack(L), np.vstack(P)


def metrics(vl, vp, tl, tp, test_prompts, test_empty):
    taus = []
    for i in range(4):
        best_f, best_t = 0, 0.5
        for t in np.arange(0.15, 0.85, 0.01):
            f = f1_score(vl[:, i], (vp[:, i] >= t).astype(int), zero_division=0)
            if f > best_f: best_f, best_t = f, t
        taus.append(round(float(best_t), 2))
    pred = np.stack([(tp[:, i] >= taus[i]).astype(int) for i in range(4)], axis=1)
    prec, rec, f1, _ = precision_recall_fscore_support(tl, pred, average=None, zero_division=0)
    safe = lambda fn, y, s: float(fn(y, s)) if 0 < y.sum() < len(y) else float("nan")
    rng = np.random.RandomState(42); n = len(tl); boots = []
    for _ in range(2000):
        idx = rng.choice(n, n, replace=True)
        boots.append(np.mean([f1_score(tl[idx, i], pred[idx, i], zero_division=0) for i in range(4)]))
    # Same metric on unique prompts only (first copy of each duplicated prompt text)
    keep = ~pd.Series(test_prompts).map(norm).duplicated().values
    f1_u = precision_recall_fscore_support(tl[keep], pred[keep], average=None, zero_division=0)[2]
    # Same metric without the rows whose prompt is empty
    ne = ~np.asarray(test_empty)
    f1_ne = precision_recall_fscore_support(tl[ne], pred[ne], average=None, zero_division=0)[2]
    per = lambda v: dict(zip(LABEL_NAMES, [round(float(x), 4) for x in v]))
    return {"thresholds": dict(zip(LABEL_NAMES, taus)),
            "test_precision": per(prec), "test_recall": per(rec), "test_f1": per(f1),
            "test_macro_f1": round(float(f1.mean()), 4),
            "test_macro_f1_ci95": [round(float(x), 4) for x in np.percentile(boots, [2.5, 97.5])],
            "test_roc_auc": per([safe(roc_auc_score, tl[:, i], tp[:, i]) for i in range(4)]),
            "test_ap": per([safe(average_precision_score, tl[:, i], tp[:, i]) for i in range(4)]),
            "test_confusion_TN_FP_FN_TP": {n_: confusion_matrix(tl[:, i], pred[:, i], labels=[0, 1]).ravel().tolist()
                                           for i, n_ in enumerate(LABEL_NAMES)},
            "test_positives": dict(zip(LABEL_NAMES, tl.sum(0).astype(int).tolist())),
            "unique_prompt_test_rows": int(keep.sum()),
            "unique_prompt_test_macro_f1": round(float(f1_u.mean()), 4),
            "non_empty_prompt_test_rows": int(ne.sum()),
            "non_empty_prompt_test_macro_f1": round(float(f1_ne.mean()), 4)}


# ──────────────────────────────────────────────────────────────────────────────
# 3. Report
# ──────────────────────────────────────────────────────────────────────────────
def write_report(info, runs):
    L = ["# Stage 1 side experiment: task-level split", "",
         "Released split = rows assigned at random (paper). Task-level split = every copy of a task in one split.", "",
         "## Overlap between evaluation data and training data", "",
         "| Split | Rows | Tasks | Rows whose task is in train | Rows whose exact prompt is in train |",
         "|---|---|---|---|---|"]
    for name, ov in (("released", info["overlap_released"]), ("task-level", info["overlap_task_split"])):
        for s in ("val", "test"):
            o = ov[s]
            L.append(f"| {name} {s} | {o['rows']} | {o['tasks']} | {o['rows_whose_task_is_in_train']} | {o['rows_whose_prompt_text_is_in_train']} |")
    L += ["", f"Synthetic prompts: {info['augmented_rows']} (training only). Identical to a benchmark prompt: "
          f"{info['augmented_identical_to_benchmark']}; sharing a function name with one: {info['augmented_sharing_function_name']}.", "",
          f"Rows with an EMPTY prompt (all labelled with all four types): released split {info['empty_prompt_rows']}, "
          f"task-level split {info['empty_prompt_rows_task_split']}. They share one input text, so they form one task group, kept in train.", "",
          f"Trivial baseline (predict every type for every prompt), test macro-F1: released split "
          f"{info['all_positive_baseline_macro_f1']['released_test']}, task-level split {info['all_positive_baseline_macro_f1']['task_split_test']}.", ""]
    if runs:
        keys = ["test_macro_f1"] + [f"f1_{n}" for n in LABEL_NAMES] + [f"auc_{n}" for n in LABEL_NAMES]
        rows = []
        for r in runs:
            m = r["metrics"]
            rows.append([m["test_macro_f1"]] + [m["test_f1"][n] for n in LABEL_NAMES] + [m["test_roc_auc"][n] for n in LABEL_NAMES])
        arr = np.array(rows, dtype=float)
        paper = [PAPER["macro_f1"]] + PAPER["f1"] + PAPER["roc_auc"]
        L += ["## Test results", "",
              "| Metric | Paper (released split) | " + " | ".join(f"Seed {r['seed']}" for r in runs) + " | Mean ± SD |",
              "|---|---|" + "---|" * len(runs) + "---|"]
        for j, k in enumerate(keys):
            L.append(f"| {k} | {paper[j]:.3f} | " + " | ".join(f"{v:.3f}" for v in arr[:, j]) +
                     f" | {np.nanmean(arr[:, j]):.3f} ± {np.nanstd(arr[:, j], ddof=1) if len(runs) > 1 else 0:.3f} |")
        L += ["", "Per seed: macro-F1 95% bootstrap CI " +
              "; ".join(f"seed {r['seed']}: {r['metrics']['test_macro_f1_ci95']}" for r in runs),
              "Per seed: macro-F1 on unique test prompts only " +
              "; ".join(f"seed {r['seed']}: {r['metrics']['unique_prompt_test_macro_f1']}" for r in runs),
              "Per seed: macro-F1 without empty-prompt rows " +
              "; ".join(f"seed {r['seed']}: {r['metrics']['non_empty_prompt_test_macro_f1']}" for r in runs),
              "Per seed: thresholds " + "; ".join(f"seed {r['seed']}: {r['metrics']['thresholds']}" for r in runs)]
    open(f"{OUT}/report.md", "w", encoding="utf-8").write("\n".join(L) + "\n")


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--split-only", action="store_true", help="only build the split and the overlap check")
    ap.add_argument("--no-save", action="store_true", help="do not save checkpoints")
    ap.add_argument("--new-split", action="store_true", help=f"ignore {SPLIT_FILE} and build the split again")
    ap.add_argument("--out", default=OUT, help="output folder, e.g. on a mounted Google Drive so a disconnect loses nothing")
    a = ap.parse_args()
    OUT = a.out
    os.makedirs(OUT, exist_ok=True)
    logf = open(f"{OUT}/log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg); logf.write(msg + "\n"); logf.flush()

    df = load_annotations(ANNOTATIONS).reset_index(drop=True)
    # 19 rows have an empty prompt. pandas 2 (used for the paper) turns them into the text "nan";
    # pandas 3 keeps NaN. Fix the text to "nan" so every pandas version trains on the same input.
    empty = df["prompt"].isna() | (df["prompt"].astype("object").map(lambda x: str(x).strip()) == "")
    df["input_text"] = [("nan" if e else str(x)) for e, x in zip(empty, df["prompt"])]
    groups, part = split_by_task(df)
    if os.path.exists(SPLIT_FILE) and not a.new_split:
        frozen = pd.read_csv(SPLIT_FILE)
        assert len(frozen) == len(df) and (frozen["row"].values == df.index.values).all(), "split file does not match the data"
        groups, part = frozen["task_group"].values, frozen["split"].values
        log(f"Using the frozen split in {SPLIT_FILE}")
    else:
        import sklearn
        log(f"Building a new split with scikit-learn {sklearn.__version__} (frozen split uses 1.6.1)")
    # The empty-prompt rows share one input text ("nan") and all carry the labels 1,1,1,1, so they
    # form one 19-row group. Keep that group in TRAIN: as a test group it would only measure
    # whether the model memorised "nan", and it would make the trivial baseline look strong.
    part = np.where(empty, "train", part)   # no-op for the frozen split, which already does this
    tr0, va0, te0 = split_original(df)
    released = np.array(["train"] * len(df), dtype=object)
    released[va0.index] = "val"; released[te0.index] = "test"

    aug = pd.DataFrame(json.load(open(AUGMENTED, encoding="utf-8"))).rename(
        columns={"func": "func_label", "param": "param_label", "dep": "dep_label", "ctx": "ctx_label"})
    aug["input_text"] = aug["prompt"]
    for c in LABEL_COLS:
        aug[c] = aug[c].astype(int)
    bench_p = set(df["prompt"].map(norm)); fn = lambda t: set(re.findall(r"def\s+(\w+)", str(t)))
    bench_fn = set().union(*df["prompt"].map(fn))

    info = {"rows": len(df), "task_groups": int(groups.max() + 1),
            "overlap_released": overlap_stats(df, released, groups),
            "overlap_task_split": overlap_stats(df, part, groups),
            "augmented_rows": len(aug),
            "augmented_identical_to_benchmark": int(aug["prompt"].map(norm).isin(bench_p).sum()),
            "augmented_sharing_function_name": int(aug["prompt"].map(lambda t: bool(fn(t) & bench_fn)).sum()),
            "empty_prompt_rows": {s: int(empty[released == s].sum()) for s in ("train", "val", "test")},
            "empty_prompt_rows_task_split": {s: int(empty[part == s].sum()) for s in ("train", "val", "test")},
            # Trivial baseline: say "ambiguous" for every type on every prompt
            "all_positive_baseline_macro_f1": {
                "released_test": round(float(f1_score(df.loc[released == "test", LABEL_COLS].values,
                                                      np.ones((int((released == "test").sum()), 4)), average="macro")), 4),
                "task_split_test": round(float(f1_score(df.loc[part == "test", LABEL_COLS].values,
                                                        np.ones((int((part == "test").sum()), 4)), average="macro")), 4)},
            "label_positives": {s: df.loc[part == s, LABEL_COLS].sum().astype(int).tolist() for s in ("train", "val", "test")}}
    log(f"Rows {info['rows']} -> {info['task_groups']} task groups")
    log("Released split  : " + json.dumps(info["overlap_released"]))
    log("Task-level split: " + json.dumps(info["overlap_task_split"]))
    log("Positives per split [F,P,D,C]: " + json.dumps(info["label_positives"]))
    log("Predict-every-type baseline macro-F1: " + json.dumps(info["all_positive_baseline_macro_f1"]))
    log("Empty-prompt rows (all labelled 1,1,1,1) released / task-level: "
        + json.dumps(info["empty_prompt_rows"]) + " / " + json.dumps(info["empty_prompt_rows_task_split"]))
    assert info["overlap_task_split"]["test"]["rows_whose_task_is_in_train"] == 0
    assert info["overlap_task_split"]["val"]["rows_whose_task_is_in_train"] == 0
    pd.DataFrame({"row": df.index, "task_group": groups, "split": part, "released_split": released,
                  "source_dataset": df["source_dataset"], "source_folder": df["source_folder"],
                  "sample_id": df["sample_id"], "name": df["name"]}).to_csv(f"{OUT}/split_assignment.csv", index=False, lineterminator="\n")
    split_sha = hashlib.sha256(open(f"{OUT}/split_assignment.csv", "rb").read()).hexdigest()
    info["split_sha256"] = split_sha
    log(f"Split fingerprint (SHA-256 of split_assignment.csv): {split_sha[:16]}...")
    json.dump(info, open(f"{OUT}/split_info.json", "w"), indent=2)

    # Resume: keep the seeds already finished in this output folder (same split only).
    runs = []
    if os.path.exists(f"{OUT}/metrics.json"):
        prev = json.load(open(f"{OUT}/metrics.json"))
        if prev.get("split_sha256") == split_sha:
            runs = prev["runs"]
            log("Resuming: seeds already done " + str([r["seed"] for r in runs]))
    if not a.split_only:
        log(f"Device: {DEVICE}" + ("" if DEVICE.type == "cuda" else "  (no GPU: this will be very slow)"))
        cols = ["input_text"] + LABEL_COLS
        train_df = pd.concat([df.loc[part == "train", cols], aug[cols]], ignore_index=True)
        val_df, test_df = df.loc[part == "val"], df.loc[part == "test"]
        log(f"Train {len(train_df)} (benchmark {int((part=='train').sum())} + synthetic {len(aug)}) | Val {len(val_df)} | Test {len(test_df)}")
        for seed in a.seeds:
            if any(r["seed"] == seed for r in runs):
                continue
            model, tok = train(train_df.sample(frac=1, random_state=SEED).reset_index(drop=True), val_df, seed, a.epochs, a.lr, log)
            vl, vp = scores(model, tok, val_df); tl, tp = scores(model, tok, test_df)
            m = metrics(vl, vp, tl, tp, test_df["input_text"].values, empty[part == "test"].values)
            log(f"seed {seed}: TEST macro-F1 {m['test_macro_f1']} CI {m['test_macro_f1_ci95']} | F1 {m['test_f1']} | AUC {m['test_roc_auc']}")
            runs.append({"seed": seed, "metrics": m})
            pd.DataFrame(tp, columns=[f"s_{k}" for k in AMB_KEYS]).assign(
                **{f"y_{k}": tl[:, i].astype(int) for i, k in enumerate(AMB_KEYS)},
                prompt=test_df["input_text"].values).to_csv(f"{OUT}/test_scores_seed{seed}.csv", index=False)
            if not a.no_save:
                os.makedirs(CKPT_DIR, exist_ok=True)
                torch.save(model.state_dict(), f"{CKPT_DIR}/detector_tasksplit_seed{seed}.pt")
            runs.sort(key=lambda r: r["seed"])
            json.dump({"protocol": "task-level split; otherwise as stage1/03_train.py + 04_evaluate.py",
                       "epochs": a.epochs, "lr": a.lr, "split_sha256": split_sha, "runs": runs}, open(f"{OUT}/metrics.json", "w"), indent=2)
            del model; torch.cuda.empty_cache() if DEVICE.type == "cuda" else None
    write_report(info, runs)
    log(f"Wrote {OUT}/report.md")


if __name__ == "__main__":
    main()
