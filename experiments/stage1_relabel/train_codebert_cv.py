"""Stage 1 detector (CodeBERT) on the final prompt-only v3.2 labels, with grouped cross-validation.

Why cross-validation instead of one 70/15/15 split: the labels are per unique prompt (301 prompts,
277 task groups). One split would leave ~45 test prompts and a very wide confidence interval.
Here every prompt is tested exactly once per seed (5 outer folds, tasks never split), and the
same folds are used for every label set and every baseline, so all numbers are comparable.

Per outer fold:  train portion -> inner group split (80% fit / 20% threshold tuning)
                 fit CodeBERT on the 80%, tune one threshold per type on the 20% (grid 0.05..0.95),
                 score the held-out fold.
Model and training settings follow the released detector (stage1/common.py, stage1/03_train.py):
CodeBERT + 2-layer head, max_len 512, batch 16, AdamW lr 2e-5, wd 0.01, 10% warm-up, 18 epochs.
Differences, on purpose:
  * unique prompts only (copies of a prompt carry the same label and the same task group)
  * the 19 empty prompts are dropped (a prompt-only label is meaningless without a prompt)
  * the 530 synthetic prompts are used only with --synth, and only in the FIT part of each fold
  * the new real pool prompts (other documented functions of the CoderEval project files, v3.2 three-model
    labels) are used only with --pool, only in the FIT part, and in each outer fold every pool prompt from
    a file that holds one of that fold's TEST prompts is left out
    (never in validation or test), with their own v3.2 three-model labels
    (data/stage1_synth530_labels_v3_2.csv, checksum checked)
Variant name = encoder + options, e.g. codebert+pool+pw+es+soft+freeze+ht+tag+pst. Encoders: codebert (default),
unixcoder, graphcodebert. Options (each changes nothing unless named):
  +synth / +pool  extra training prompts (FIT part only)      +pw   class weights      +es  keep best epoch (val AUC)
  +soft    train on annotator votes/3 (data/stage1_v32_votes.csv); validation and test keep the 0/1 majority
  +freeze  train only the top 4 encoder layers and the head     +ht   keep start AND end of prompts over 512 tokens
  +tag     prefix the benchmark name to the input               +pst  one threshold per benchmark (tuned on validation)
With any '+pst' variant the TF-IDF baselines are also run with per-benchmark thresholds. Every run also saves
val_*.csv (validation probabilities) so seed ensembles and fusions can be tuned on validation (ensemble_eval.py).
Label sets: "new" = v3.2 3-model majority (data/stage1_labels_v3_2_majority.csv, checksum checked);
            "old" = released labels, majority over the copies of each prompt (the comparison).
Baselines on the same folds and the same inner split: predict every type, source only, TF-IDF + LR.

Run (Kaggle 2x T4: --labels new on GPU 0, --labels old on GPU 1, about 60-70 minutes each):
  python experiments/stage1_relabel/train_codebert_cv.py --labels new --seeds 42 43 44 --out OUT
  python experiments/stage1_relabel/train_codebert_cv.py --summarize --out OUT     # tables only, no GPU
Smoke test on CPU (tiny random model, 1 fold, 1 epoch):
  python experiments/stage1_relabel/train_codebert_cv.py --smoke
"""
import argparse, glob, hashlib, json, os, random, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import learnability as LB          # noqa: E402  (also sets the working directory to the repo root)
import common as C                 # noqa: E402
import torch, torch.nn as nn       # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score   # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit    # noqa: E402

K, TYPES = LB.K, LB.TYPES
GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)
LABELS_FILE = "data/stage1_labels_v3_2_majority.csv"
RELABEL_RUN = "outputs/stage1_relabel_v3_2"
N_OUTER = 5
MAXLEN = C.MAX_LEN          # 512, as the released detector; smoke mode uses 128


# ── data and folds ──────────────────────────────────────────────────────────
def load(sha_check=True):
    if sha_check:
        want = open(LABELS_FILE + ".sha256").read().split()[0]
        got = hashlib.sha256(open(LABELS_FILE, "rb").read()).hexdigest()
        assert got == want, f"{LABELS_FILE} changed (sha256 {got[:16]} != {want[:16]})"
    W, _ = LB.data(RELABEL_RUN)                      # 301 prompts with text, task group, old/new labels
    F = pd.read_csv(LABELS_FILE).set_index("prompt_id")
    assert len(W) == len(F) == 301 and (W[K].values == F.loc[W["prompt_id"], K].values).all(), \
        "labels in the run folder and the frozen label file differ"
    Y = {"new": W[K].astype(int).values,
         "old": np.column_stack([(W[f"old_{k}"] >= .5).astype(int) for k in K])}
    return W.reset_index(drop=True), Y


def folds(W, Ynew, seed):
    """Outer fold per prompt; stratified by benchmark + new-label pattern, grouped by task.
    Same folds for every label set, so old vs new is a paired comparison."""
    strat = W["source"].astype(str) + "-" + pd.Series(Ynew.astype(str).tolist()).str.join("")
    f = np.empty(len(W), dtype=int)
    for k, (_, te) in enumerate(StratifiedGroupKFold(N_OUTER, shuffle=True, random_state=seed).split(W, strat, W["group"])):
        f[te] = k
    return f


def inner_split(W, tr, seed):
    a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(tr, groups=W["group"].values[tr]))
    return tr[a], tr[b]


FOLDS_FILE = "data/stage1_v32_cv_folds.csv"   # frozen outer folds + inner fit/val split per seed


def plan(W, Ynew, seed):
    """(outer fold per prompt, {k: (fit, val)}). Read from FOLDS_FILE when it has this seed, so every
    machine uses identical folds whatever its scikit-learn version; otherwise build them."""
    if os.path.exists(FOLDS_FILE):
        Fz = pd.read_csv(FOLDS_FILE)
        if f"s{seed}_fold" in Fz:
            assert (Fz["prompt_id"].values == W["prompt_id"].values).all(), "folds file does not match the prompts"
            fo = Fz[f"s{seed}_fold"].values
            inner = {k: (np.where(Fz[f"s{seed}_k{k}"].values == "fit")[0], np.where(Fz[f"s{seed}_k{k}"].values == "val")[0])
                     for k in range(N_OUTER)}
            return fo, inner, True
    fo = folds(W, Ynew, seed)
    inner = {k: inner_split(W, np.where(fo != k)[0], seed) for k in range(N_OUTER)}
    return fo, inner, False


def freeze_folds(W, Ynew, seeds):
    Fz = pd.DataFrame({"prompt_id": W["prompt_id"], "group": W["group"], "source": W["source"]})
    for seed in seeds:
        fo = folds(W, Ynew, seed); Fz[f"s{seed}_fold"] = fo
        for k in range(N_OUTER):
            fit, val = inner_split(W, np.where(fo != k)[0], seed)
            role = np.full(len(W), "test", dtype=object); role[fit] = "fit"; role[val] = "val"
            Fz[f"s{seed}_k{k}"] = role
            assert not set(W["group"].values[fit]) & set(W["group"].values[val]) and \
                   not set(W["group"].values[fo != k]) & set(W["group"].values[fo == k]), "task split across parts"
    Fz.to_csv(FOLDS_FILE, index=False, lineterminator="\n")
    h = hashlib.sha256(open(FOLDS_FILE, "rb").read()).hexdigest()
    open(FOLDS_FILE + ".sha256", "w").write(f"{h}  {os.path.basename(FOLDS_FILE)}\n")
    print("froze", FOLDS_FILE, h[:16])


def tune(y, p):
    return float(GRID[np.argmax([f1_score(y, p >= t, zero_division=0) for t in GRID])]) if 0 < y.sum() < len(y) else 0.5


# ── CodeBERT ────────────────────────────────────────────────────────────────
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def frame(W, Y, idx):
    d = pd.DataFrame({"input_text": W["text"].values[idx]})
    for j, c in enumerate(C.LABEL_COLS):
        d[c] = Y[idx, j]
    return d


HEAD_TOKENS = 128   # '+ht': keep the first 128 and the last (max_len - 2 - 128) tokens of a long prompt


class HeadTailDataset(C.AmbiguityDataset):
    """Like C.AmbiguityDataset, but a prompt longer than max_len keeps its start AND its end
    (long SWE-bench issues often state the actual request near the end) instead of only its start."""

    def __getitem__(self, idx):
        tk, n = self.tokenizer, self.max_len - 2
        ids = tk(self.texts[idx], add_special_tokens=False, truncation=False)["input_ids"]
        if len(ids) > n:
            h = min(HEAD_TOKENS, n // 4)
            ids = ids[:h] + ids[len(ids) - (n - h):]
        ids = [tk.cls_token_id] + ids + [tk.sep_token_id]
        pad = self.max_len - len(ids)
        return {"input_ids": torch.tensor(ids + [tk.pad_token_id] * pad),
                "attention_mask": torch.tensor([1] * len(ids) + [0] * pad),
                "labels": torch.tensor(self.labels[idx], dtype=torch.float32)}


def fit_predict(W, Y, fit, val, test, seed, epochs, model_name, log, tag, pos_weight=False, early_stop=False,
                soft_fit=None, train_top=0, head_tail=False):
    """pos_weight: weight positives by neg/pos of the fit labels (rare types count more).
    early_stop: after each epoch score the inner validation part (mean AUC over types) and keep the
    best epoch's weights. Both use only fit/val prompts, never the test fold.
    soft_fit: training targets for the fit rows (annotator votes / 3) instead of the 0/1 majority;
    validation (early stopping, thresholds) and test always use the 0/1 majority labels.
    train_top: if > 0, freeze the embeddings and all but the top `train_top` encoder layers.
    head_tail: keep the start and the end of prompts longer than max_len (HeadTailDataset)."""
    from torch.utils.data import DataLoader
    from torch.optim import AdamW
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup
    set_seed(seed)
    tok = AutoTokenizer.from_pretrained(model_name)
    DS = HeadTailDataset if head_tail else C.AmbiguityDataset
    Yt = Y.astype(np.float32).copy()
    if soft_fit is not None:
        Yt[fit] = soft_fit
    tl = DataLoader(DS(frame(W, Yt, fit), tok, max_len=MAXLEN), batch_size=C.BATCH_SIZE, shuffle=True)
    model = C.AmbiguityDetector(model_name=model_name).to(C.DEVICE)
    if train_top:
        enc = model.encoder
        for p in enc.embeddings.parameters():
            p.requires_grad = False
        layers = enc.encoder.layer
        for layer in layers[:max(0, len(layers) - train_top)]:
            for p in layer.parameters():
                p.requires_grad = False
    params = [p for p in model.parameters() if p.requires_grad]
    opt = AdamW(params, lr=2e-5, weight_decay=0.01)
    total = len(tl) * epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    def probs(idx):
        out = []
        model.eval()
        with torch.no_grad():
            for b in DataLoader(DS(frame(W, Y, idx), tok, max_len=MAXLEN), batch_size=C.BATCH_SIZE):
                out.append(model.predict_proba(b["input_ids"].to(C.DEVICE), b["attention_mask"].to(C.DEVICE)).cpu().numpy())
        return np.vstack(out)

    pw = None
    if pos_weight:
        pos = Y[fit].sum(0).clip(min=1); pw = torch.tensor((len(fit) - pos) / pos, dtype=torch.float32).to(C.DEVICE)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw); t0 = time.time()
    best, best_ep, best_state = -1.0, epochs, None
    for ep in range(epochs):
        model.train(); trl = 0
        for b in tl:
            opt.zero_grad()
            loss = crit(model(b["input_ids"].to(C.DEVICE), b["attention_mask"].to(C.DEVICE)), b["labels"].to(C.DEVICE))
            loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); trl += loss.item()
        if early_stop:
            pvv = probs(val); yv = Y[val]
            aucs = [roc_auc_score(yv[:, j], pvv[:, j]) for j in range(4) if 0 < yv[:, j].sum() < len(yv)]
            sc = float(np.mean(aucs)) if aucs else -ep
            if sc > best:
                best, best_ep = sc, ep + 1
                best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    if early_stop and best_state is not None:
        model.load_state_dict(best_state)
    log(f"  {tag}: {epochs} epochs{f', kept epoch {best_ep} (val AUC {best:.3f})' if early_stop else ''}, "
        f"{sum(p.numel() for p in params) / 1e6:.1f}M trainable, last train loss {trl/len(tl):.4f}, {time.time()-t0:.0f}s")
    pv, pt = probs(val), probs(test)
    del model; torch.cuda.empty_cache() if C.DEVICE.type == "cuda" else None
    return pv, pt


SYNTH_PROMPTS = "data/stage1_synth530_prompts.csv"
SYNTH_LABELS = "data/stage1_synth530_labels_v3_2.csv"     # 3-model majority, made after the chat labelling


def load_synth():
    """Synthetic prompts with their v3.2 majority labels. TRAINING ONLY: they are appended to the fit
    part of every fold and never appear in validation or test."""
    want = open(SYNTH_LABELS + ".sha256").read().split()[0]
    got = hashlib.sha256(open(SYNTH_LABELS, "rb").read()).hexdigest()
    assert got == want, f"{SYNTH_LABELS} checksum mismatch: {got} != {want}"
    L = pd.read_csv(SYNTH_LABELS)
    assert (L["n_annotators"] == 3).all(), "every synthetic prompt must carry all 3 annotators"
    S = pd.read_csv(SYNTH_PROMPTS).merge(L[["prompt_id"] + K], on="prompt_id")
    assert len(S) == len(L) > 0, "synthetic prompts and labels do not line up"
    return pd.DataFrame({"prompt_id": S["prompt_id"], "text": S["prompt"].astype(str), "source": "synthetic",
                         "group": -1 - np.arange(len(S))}), S[K].astype(int).values


POOL_PROMPTS = "data/stage1_realpool_prompts.csv"
POOL_LABELS = "data/stage1_realpool_labels_v3_2.csv"        # 3-model majority (pool_majority.py)
EVAL_BLOCKS = "data/stage1_v32_prompt_blocks.csv"           # file of each CoderEval evaluation prompt


def load_pool():
    """New real pool prompts with their v3.2 majority labels and file ("block"). TRAINING ONLY."""
    for f in (POOL_PROMPTS, POOL_LABELS):
        want = open(f + ".sha256").read().split()[0]
        got = hashlib.sha256(open(f, "rb").read()).hexdigest()
        assert got == want, f"{f} checksum mismatch: {got} != {want}"
    L = pd.read_csv(POOL_LABELS)
    assert (L["n_annotators"] == 3).all(), "every pool prompt must carry all 3 annotators"
    S = pd.read_csv(POOL_PROMPTS).merge(L[["prompt_id"] + K], on="prompt_id")
    assert len(S) == len(L) > 0, "pool prompts and labels do not line up"
    return pd.DataFrame({"prompt_id": S["prompt_id"], "text": S["prompt"].astype(str), "source": "pool",
                         "group": -100000 - np.arange(len(S)), "block": S["block"]}), S[K].astype(int).values


def pool_rows(W, te):
    """Pool rows allowed in a fold's training: none from a file that holds a test prompt of the fold."""
    blocks = pd.read_csv(EVAL_BLOCKS).set_index("prompt_id")["block"]
    banned = set(blocks.reindex(W["prompt_id"].iloc[te]).dropna())
    return np.where(~PW["block"].isin(banned).values)[0]


SWEPOOL_PROMPTS = "data/stage1_swepool_prompts.csv"          # build_swe_pool.py: Django issues not in the 111
SWEPOOL_LABELS = "data/stage1_swepool_labels_v3_2.csv"       # 3-model majority (swepool_majority.py)
SWEPOOL_VOTES = "data/stage1_swepool_votes.csv"              # annotator votes 0-3, for '+soft'
SWE_TEST_FILES = "data/stage1_v32_swe_test_files.csv"        # files the gold patch of each SWE-bench test prompt edits


def load_swepool():
    """SWE-bench pool issues with their v3.2 majority labels and the files their gold patch edits. TRAINING ONLY."""
    for f in (SWEPOOL_PROMPTS, SWEPOOL_LABELS, SWE_TEST_FILES):
        want = open(f + ".sha256").read().split()[0]
        got = hashlib.sha256(open(f, "rb").read()).hexdigest()
        assert got == want, f"{f} checksum mismatch: {got} != {want}"
    L = pd.read_csv(SWEPOOL_LABELS)
    assert (L["n_annotators"] == 3).all(), "every SWE-bench pool issue must carry all 3 annotators"
    S = pd.read_csv(SWEPOOL_PROMPTS).merge(L[["prompt_id"] + K], on="prompt_id")
    assert len(S) == len(L) > 0, "SWE-bench pool prompts and labels do not line up"
    return pd.DataFrame({"prompt_id": S["prompt_id"], "text": S["prompt"].astype(str), "source": "swe-pool",
                         "group": -200000 - np.arange(len(S)),
                         "files": S["files"].fillna("").str.split(";").map(lambda x: set(x) - {""})}), S[K].astype(int).values


def swepool_rows(W, te):
    """SWE-bench pool issues allowed in a fold's training: none whose gold patch edits a file that the gold
    patch of a SWE-bench test prompt of this fold edits (the same code area would leak into training)."""
    tf = pd.read_csv(SWE_TEST_FILES).set_index("prompt_id")["files"].fillna("").str.split(";")
    ids = [i for i in W["prompt_id"].iloc[te] if i in tf.index]
    banned = set().union(*[set(tf.loc[i]) for i in ids]) - {""} if ids else set()
    return np.where(~SPW["files"].map(lambda f: bool(f & banned)).values)[0]


# ── options added after the pool run (each only active when named in the variant) ──
VOTES_FILE = "data/stage1_v32_votes.csv"   # annotator votes 0-3 per type (build_votes.py), for '+soft'
ENCODERS = {"codebert": "microsoft/codebert-base", "unixcoder": "microsoft/unixcoder-base",
            "graphcodebert": "microsoft/graphcodebert-base"}
OPTIONS = {"synth", "pool", "swepool", "pw", "es", "soft", "freeze", "ht", "tag", "pst"}
TRAIN_TOP = 4                                # '+freeze': train only the top 4 encoder layers and the head
SOURCE_TAG = {"coderEval": "[CoderEval] ", "swe-bench": "[SWE-bench] ", "pool": "[CoderEval] ", "swe-pool": "[SWE-bench] ",
              "synthetic": "[synthetic] "}


def load_votes():
    want = open(VOTES_FILE + ".sha256").read().split()[0]
    got = hashlib.sha256(open(VOTES_FILE, "rb").read()).hexdigest()
    assert got == want, f"{VOTES_FILE} checksum mismatch: {got} != {want}"
    V = pd.read_csv(VOTES_FILE).set_index("prompt_id")
    if os.path.exists(SWEPOOL_VOTES):          # votes of the SWE-bench pool issues, kept in their own file
        want = open(SWEPOOL_VOTES + ".sha256").read().split()[0]
        assert hashlib.sha256(open(SWEPOOL_VOTES, "rb").read()).hexdigest() == want, f"{SWEPOOL_VOTES} checksum mismatch"
        V = pd.concat([V, pd.read_csv(SWEPOOL_VOTES).set_index("prompt_id")])
        assert V.index.is_unique
    return V[[f"v_{k}" for k in K]] / 3.0


def tune_by_source(src_val, src_test, y, p):
    """'+pst': one threshold per benchmark, tuned on that benchmark's validation prompts.
    Falls back to the pooled threshold when a benchmark's validation part has no positive or no negative."""
    t_all = tune(y, p)
    out = np.full(len(src_test), t_all)
    for s in np.unique(src_test):
        m = src_val == s
        if m.sum() and 0 < y[m].sum() < m.sum():
            out[src_test == s] = tune(y[m], p[m])
    return out


# ── baselines on the same folds ─────────────────────────────────────────────
def baseline(kind, W, Y, fit, val, test):
    if kind == "predict every type":
        return np.ones((len(val), 4)), np.ones((len(test), 4))
    Xa, Xv, Cv = LB.featurize(kind, W, None, fit, val)
    _, Xt, _ = LB.featurize(kind, W, None, fit, test)
    pv = np.column_stack([LB.lr_probs(Xa, Y[fit, j], Xv, Cv) for j in range(4)])
    pt = np.column_stack([LB.lr_probs(Xa, Y[fit, j], Xt, Cv) for j in range(4)])
    return pv, pt


# ── one label set, all seeds, resumable ─────────────────────────────────────
def run(a, W, Y, log):
    global SW, SY, PW, PY, SPW, SPY
    if a.swepool:
        SPW, SPY = load_swepool()
        log(f"SWE-bench pool training issues: {len(SPW)}, positive rate F/P/D/C {SPY.mean(0).round(3).tolist()}")
    if a.pool:
        PW, PY = load_pool()
        log(f"pool training prompts: {len(PW)}, positive rate F/P/D/C {PY.mean(0).round(3).tolist()}")
    if a.synth:
        SW, SY = load_synth()
        log(f"synthetic training prompts: {len(SW)}, positive rate F/P/D/C {SY.mean(0).round(3).tolist()}")
    for v in a.variants:
        assert v.split("+")[0] in ENCODERS and set(v.split("+")[1:]) <= OPTIONS, f"unknown variant {v}"
    VOTE = None
    if any("+soft" in v for v in a.variants):
        VOTE = load_votes()
        log(f"soft targets: annotator votes/3 from {VOTES_FILE} ({len(VOTE)} prompts)")
    use_pst_base = any("+pst" in v for v in a.variants)
    for seed in a.seeds:
        fo, inner, frozen = plan(W, Y["new"], seed)
        log(f"seed {seed}: {'frozen folds from ' + FOLDS_FILE if frozen else 'folds built with this scikit-learn'}")
        pd.DataFrame({"prompt_id": W["prompt_id"], "group": W["group"], "fold": fo}).to_csv(
            f"{a.out}/folds_seed{seed}.csv", index=False, lineterminator="\n")
        for lab in a.labels:
            methods = (a.variants if not a.no_codebert else []) + ["predict every type", "source", "tfidf"]
            if a.synth and lab == "new":
                methods += ["tfidf+synth"]
            if a.pool and lab == "new":
                methods += ["tfidf+pool"]
            if a.swepool and lab == "new":
                methods += ["tfidf+pool+swepool"] if a.pool else ["tfidf+swepool"]
            if use_pst_base:     # fair comparison: the baselines also get per-benchmark thresholds
                methods += ["tfidf+pst"] + (["tfidf+pool+pst"] if a.pool and lab == "new" else [])
                if a.swepool and lab == "new":
                    methods += ["tfidf+pool+swepool+pst"] if a.pool else ["tfidf+swepool+pst"]
            for method in methods:
                mopts = set(method.split("+")[1:])
                use_synth, use_pool, use_swepool = "synth" in mopts, "pool" in mopts, "swepool" in mopts
                if (use_synth and (lab != "new" or not a.synth)) or (use_pool and (lab != "new" or not a.pool)) \
                        or (use_swepool and (lab != "new" or not a.swepool)):
                    continue
                fn = f"{a.out}/oof_{lab}_{method.replace(' ', '_')}_seed{seed}.csv"
                if os.path.exists(fn):
                    continue
                P, T = np.zeros(Y[lab].shape), np.zeros(Y[lab].shape)
                VALROWS = []      # validation probabilities, saved so ensembles / fusions can tune thresholds later
                for k in range(N_OUTER if not a.smoke else 1):
                    tr, te = np.where(fo != k)[0], np.where(fo == k)[0]
                    fit, val = inner[k]
                    if a.max_train:
                        fit, te = fit[:a.max_train], te[:a.max_train]
                    WW, YY, ff = W[["prompt_id", "text", "source", "group"]], Y[lab], fit
                    for use, XW, XY, rows in ((use_synth, globals().get("SW"), globals().get("SY"), None),
                                              (use_pool, globals().get("PW"), globals().get("PY"), "pool"),
                                              (use_swepool, globals().get("SPW"), globals().get("SPY"), "swepool")):
                        if not use:        # extra prompts join the FIT part only
                            continue
                        r = pool_rows(W, te) if rows == "pool" else swepool_rows(W, te) if rows == "swepool" else np.arange(len(XW))
                        if rows == "pool":
                            log(f"{method} seed {seed} fold {k}: {len(r)} of {len(XW)} pool prompts used "
                                f"({len(XW) - len(r)} share a file with a test prompt)")
                        if rows == "swepool":
                            log(f"{method} seed {seed} fold {k}: {len(r)} of {len(XW)} SWE-bench pool issues used "
                                f"({len(XW) - len(r)} edit a file that a test issue of this fold edits)")
                        ff = np.concatenate([ff, len(WW) + np.arange(len(r))])
                        WW = pd.concat([WW, XW.iloc[r][["prompt_id", "text", "source", "group"]]], ignore_index=True)
                        YY = np.vstack([YY, XY[r]])
                    enc = method.split("+")[0]
                    if enc in ENCODERS:
                        opts = set(method.split("+")[1:])
                        if "tag" in opts:          # the benchmark is known at inference time, so it may be an input
                            WW = WW.copy()
                            WW["text"] = [SOURCE_TAG.get(s, "") + t for s, t in zip(WW["source"], WW["text"])]
                        soft = None
                        if "soft" in opts:
                            soft = VOTE.reindex(WW["prompt_id"].values[ff]).values
                            assert not np.isnan(soft).any(), "a training prompt has no votes"
                            if lab != "new":
                                soft = None
                        model_name = a.model if a.smoke else (a.model if enc == "codebert" else ENCODERS[enc])
                        pv, pt = fit_predict(WW, YY, ff, val, te, seed, a.epochs, model_name, log, f"{lab} {method} seed {seed} fold {k}",
                                             pos_weight="pw" in opts, early_stop="es" in opts, soft_fit=soft,
                                             train_top=TRAIN_TOP if "freeze" in opts else 0, head_tail="ht" in opts)
                    else:
                        pv, pt = baseline(method.split("+")[0], WW, YY, ff, val, te)
                    P[te] = pt
                    if "+pst" in method:
                        src = W["source"].values
                        T[te] = np.column_stack([tune_by_source(src[val], src[te], Y[lab][val, j], pv[:, j]) for j in range(4)])
                    else:
                        T[te] = [tune(Y[lab][val, j], pv[:, j]) for j in range(4)]
                    V_ = pd.DataFrame({"fold": k, "prompt_id": W["prompt_id"].values[val], "source": W["source"].values[val]})
                    for j, k_ in enumerate(K):
                        V_[f"y_{k_}"], V_[f"p_{k_}"] = Y[lab][val, j], pv[:, j]
                    VALROWS.append(V_)
                done = np.zeros(len(W), bool)
                for k in range(N_OUTER if not a.smoke else 1):
                    done[np.where(fo == k)[0][:a.max_train] if a.max_train else fo == k] = True
                out = pd.DataFrame({"prompt_id": W["prompt_id"], "source": W["source"], "fold": fo, "scored": done})
                for j, k_ in enumerate(K):
                    out[f"y_{k_}"], out[f"p_{k_}"], out[f"t_{k_}"] = Y[lab][:, j], P[:, j], T[:, j]
                pd.concat(VALROWS, ignore_index=True).to_csv(fn.replace("/oof_", "/val_"), index=False, lineterminator="\n")
                out.to_csv(fn, index=False, lineterminator="\n")
                log(f"saved {os.path.basename(fn)} (+ validation probabilities)")


# ── tables ──────────────────────────────────────────────────────────────────
def score(df):
    y = df[[f"y_{k}" for k in K]].values; p = df[[f"p_{k}" for k in K]].values; t = df[[f"t_{k}" for k in K]].values
    f1 = [f1_score(y[:, j], p[:, j] >= t[:, j], zero_division=0) for j in range(4)]
    ok = [0 < y[:, j].sum() < len(y) and np.unique(p[:, j]).size > 1 for j in range(4)]
    auc = [roc_auc_score(y[:, j], p[:, j]) if ok[j] else np.nan for j in range(4)]
    ap = [average_precision_score(y[:, j], p[:, j]) if ok[j] else np.nan for j in range(4)]
    return np.mean(f1), f1, auc, ap


def summarize(out):
    rows = []
    for fn in sorted(glob.glob(f"{out}/oof_*_seed*.csv")):
        base = os.path.basename(fn)[4:-4]
        lab, rest = base.split("_", 1); method, seed = rest.rsplit("_seed", 1)
        D = pd.read_csv(fn); D = D[D["scored"]]
        for scope, S in (("all", D), ("coderEval", D[D.source == "coderEval"]), ("swe-bench", D[D.source == "swe-bench"])):
            if len(S) == 0:
                continue
            m, f1, auc, ap = score(S)
            rows.append(dict(labels=lab, method=method.replace("_", " "), seed=int(seed), scope=scope, n=len(S), macro_f1=m,
                             **{f"f1_{k}": v for k, v in zip(K, f1)}, mean_auc=np.nanmean(auc),
                             **{f"auc_{k}": v for k, v in zip(K, auc)}, mean_ap=np.nanmean(ap)))
    R = pd.DataFrame(rows)
    R.to_csv(f"{out}/per_seed.csv", index=False, lineterminator="\n")
    num = [c for c in R.columns if c not in ("labels", "method", "seed", "scope", "n")]
    G = R.groupby(["scope", "labels", "method"])[num].agg(["mean", "std"]).round(3)
    G.columns = [f"{a}_{b}" for a, b in G.columns]; G = G.reset_index()
    G.to_csv(f"{out}/summary.csv", index=False, lineterminator="\n")
    L = ["# CodeBERT detector, grouped 5-fold CV over unique prompts", "",
         f"Seeds: {sorted(R.seed.unique().tolist())}. Every prompt is tested once per seed; same folds for all rows.",
         "Lift = macro-F1 minus the best trivial baseline (predict every type / source only) for the same labels.", ""]
    order = ["predict every type", "source", "tfidf", "codebert"]
    order += sorted(m for m in G.method.unique() if m not in order)
    for scope in ("all", "coderEval", "swe-bench"):
        S = G[G.scope == scope]
        if S.empty: continue
        L += [f"## {scope} (n = {int(R[R.scope == scope].n.max())})", "",
              "| Labels | Method | Macro-F1 (mean ± SD) | Lift | Mean AUC | Mean AP | F1 F/P/D/C | AUC F/P/D/C |", "|---|---|---|---|---|---|---|---|"]
        for lab in ("old", "new"):
            T = S[S["labels"] == lab]
            if T.empty: continue
            triv = T[T.method.isin(["predict every type", "source"])]["macro_f1_mean"].max()
            for meth in order:
                r = T[T.method == meth]
                if r.empty: continue
                r = r.iloc[0]
                L.append(f"| {lab} | {meth} | {r.macro_f1_mean:.3f} ± {0 if np.isnan(r.macro_f1_std) else r.macro_f1_std:.3f} | "
                         f"{r.macro_f1_mean - triv:+.3f} | {r.mean_auc_mean:.3f} | {r.mean_ap_mean:.3f} | "
                         + "/".join(f"{r[f'f1_{k}_mean']:.2f}" for k in K) + " | "
                         + "/".join("–" if np.isnan(r[f'auc_{k}_mean']) else f"{r[f'auc_{k}_mean']:.2f}" for k in K) + " |")
        L.append("")
    open(f"{out}/report.md", "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="+", default=["new", "old"], choices=["new", "old"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--model", default=C.MODEL_NAME)
    ap.add_argument("--out", default="outputs/stage1_relabel_v3_2/codebert_cv")
    ap.add_argument("--no-codebert", action="store_true", help="baselines only (no GPU needed)")
    ap.add_argument("--synth", action="store_true", help=f"allow '+synth' methods: add {SYNTH_LABELS} prompts to training")
    ap.add_argument("--pool", action="store_true", help=f"allow '+pool' methods: add {POOL_LABELS} prompts to training")
    ap.add_argument("--swepool", action="store_true", help=f"allow '+swepool' methods: add {SWEPOOL_LABELS} issues to training")
    ap.add_argument("--variants", nargs="+", default=["codebert"],
                    help="CodeBERT variants: codebert, codebert+synth, codebert+synth+pw+es, ... "
                         "(+synth synthetic / +pool new real training prompts, +pw class weights, +es keep best epoch on inner validation)")
    ap.add_argument("--max-train", type=int, default=0, help="debug: cap prompts per fold")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--freeze-folds", action="store_true", help=f"write {FOLDS_FILE} for --seeds and stop")
    ap.add_argument("--smoke", action="store_true", help="CPU check: tiny random model, 1 fold, 1 epoch, 16 prompts")
    a = ap.parse_args()
    global MAXLEN
    if a.smoke:
        MAXLEN = 128
        a.model, a.epochs, a.max_train, a.seeds, a.labels = "hf-internal-testing/tiny-random-RobertaModel", 1, 16, [42], ["new"]
        if a.out == "outputs/stage1_relabel_v3_2/codebert_cv":
            a.out = "outputs/stage1_relabel_v3_2/codebert_cv_smoke"
    os.makedirs(a.out, exist_ok=True)
    if a.summarize:
        return summarize(a.out)
    logf = open(f"{a.out}/log.txt", "a", encoding="utf-8")

    def log(m):
        print(m, flush=True); logf.write(m + "\n"); logf.flush()
    W, Y = load()
    if a.freeze_folds:
        return freeze_folds(W, Y["new"], a.seeds)
    log(f"{len(W)} prompts, {W['group'].nunique()} task groups | device {C.DEVICE} | model {a.model} | labels {a.labels} | seeds {a.seeds}")
    for lab in a.labels:
        log(f"  {lab} labels positive rate F/P/D/C: {Y[lab].mean(0).round(3).tolist()}")
    run(a, W, Y, log)
    summarize(a.out)


if __name__ == "__main__":
    main()
