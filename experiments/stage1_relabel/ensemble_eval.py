"""Seed ensembles, CodeBERT + TF-IDF fusion, bootstrap CIs and paired tests on saved CV predictions.

No training and no GPU: reads the oof_*.csv (test probabilities + thresholds) and val_*.csv (validation
probabilities) written by train_codebert_cv.py in one or more run folders that share the frozen folds.

  * single     the usual per-seed result, mean over seeds (as in report.md)
  * ens        seed ensemble: per prompt, mean test probability over seeds and mean of the seeds' thresholds
               (each seed's prediction is out-of-fold for that seed, so the average is still out-of-fold)
  * fuse       for one seed and one outer fold: average CodeBERT and TF-IDF validation probabilities, tune the
               thresholds on that average (per benchmark when the CodeBERT variant has +pst), apply them to the
               averaged test probabilities. Needs val_*.csv for both. 'fuse ens' then averages over seeds.
Every threshold is chosen on validation prompts only; the test fold is never used to choose anything.

95% CIs: bootstrap over prompts (2000 resamples). Paired test: the same resamples for both methods;
p = share of resamples where the main method is not better.

  python experiments/stage1_relabel/ensemble_eval.py --runs DIR [DIR ...] --main "codebert+pool+pw+es" --out DIR
"""
import argparse, glob, os, re, sys
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

K = ["func", "param", "dep", "ctx"]
GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)
B = 2000


def tune(y, p):
    return float(GRID[np.argmax([f1_score(y, p >= t, zero_division=0) for t in GRID])]) if 0 < y.sum() < len(y) else 0.5


def macro(y, p, t):
    return np.mean([f1_score(y[:, j], p[:, j] >= t[:, j], zero_division=0) for j in range(4)]), \
           [f1_score(y[:, j], p[:, j] >= t[:, j], zero_division=0) for j in range(4)]


def collect(runs):
    """{(labels, method): {seed: (oof_df, val_df_or_None)}} from all run folders (first folder wins on clashes)."""
    R = {}
    for d in runs:
        for fn in sorted(glob.glob(os.path.join(d, "oof_*_seed*.csv"))):
            m = re.match(r"oof_(new|old)_(.+)_seed(\d+)\.csv$", os.path.basename(fn))
            if not m:
                continue
            lab, meth, seed = m.group(1), m.group(2).replace("_", " "), int(m.group(3))
            D = pd.read_csv(fn); D = D[D["scored"]].reset_index(drop=True)
            vf = fn.replace(os.sep + "oof_", os.sep + "val_").replace("/oof_", "/val_")
            V = pd.read_csv(vf) if os.path.exists(vf) else None
            R.setdefault((lab, meth), {}).setdefault(seed, (D, V))
    return R


def arrays(D):
    return (D[[f"y_{k}" for k in K]].values, D[[f"p_{k}" for k in K]].values, D[[f"t_{k}" for k in K]].values)


def ensemble(seeds):
    """Mean probability and mean threshold per prompt over seeds (prompts aligned by prompt_id)."""
    Ds = [seeds[s][0].set_index("prompt_id") for s in sorted(seeds)]
    ids = Ds[0].index
    for D in Ds[1:]:
        assert set(D.index) == set(ids), "seeds scored different prompts"
    y = Ds[0][[f"y_{k}" for k in K]].values
    p = np.mean([D.loc[ids, [f"p_{k}" for k in K]].values for D in Ds], 0)
    t = np.mean([D.loc[ids, [f"t_{k}" for k in K]].values for D in Ds], 0)
    return pd.DataFrame({"prompt_id": ids, "source": Ds[0]["source"].values}), y, p, t


def fuse_seed(a, b, per_source):
    """Fuse two methods for one seed using their validation probabilities. Returns (frame, y, p, t)."""
    (Da, Va), (Db, Vb) = a, b
    Da = Da.set_index("prompt_id")
    ids = Da.index
    Db = Db.set_index("prompt_id").loc[ids]
    y = Da[[f"y_{k}" for k in K]].values
    p = (Da[[f"p_{k}" for k in K]].values + Db[[f"p_{k}" for k in K]].values) / 2
    t = np.zeros_like(p)
    src = Da["source"].values; fold = Da["fold"].values
    for k in np.unique(fold):
        va, vb = Va[Va.fold == k].set_index("prompt_id"), Vb[Vb.fold == k].set_index("prompt_id")
        assert set(va.index) == set(vb.index), "validation parts differ between the two methods"
        vb = vb.loc[va.index]
        yv = va[[f"y_{c}" for c in K]].values
        pv = (va[[f"p_{c}" for c in K]].values + vb[[f"p_{c}" for c in K]].values) / 2
        sv = va["source"].values
        m = fold == k
        for j in range(4):
            tg = tune(yv[:, j], pv[:, j]); t[m, j] = tg
            if per_source:
                for s in np.unique(src[m]):
                    ms = sv == s
                    if ms.sum() and 0 < yv[ms, j].sum() < ms.sum():
                        t[m & (src == s), j] = tune(yv[ms, j], pv[ms, j])
    return pd.DataFrame({"prompt_id": ids, "source": src}), y, p, t


def boot(y, p, t, idx):
    """Macro-F1 for every bootstrap resample at once (same result as macro(), vectorised)."""
    I = np.asarray(idx)                          # (B, n)
    yb, pb = y[I].astype(bool), (p >= t)[I]      # (B, n, 4)
    tp = (yb & pb).sum(1); fp = (~yb & pb).sum(1); fn = (yb & ~pb).sum(1)
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
    return f1.mean(1)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--main", default=None, help="pre-declared main CodeBERT method (for the paired tests)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels", default="new")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = {m: s for (lab, m), s in collect(a.runs).items() if lab == a.labels}
    rng = np.random.default_rng(0)
    rows, preds = [], {}

    def add(name, kind, F, y, p, t, n_seeds):
        preds[name] = (F.reset_index(drop=True), y, p, t)
        for scope in ("all", "coderEval", "swe-bench"):
            m = np.ones(len(F), bool) if scope == "all" else (F["source"].values == scope)
            if not m.any():
                continue
            mf, f1 = macro(y[m], p[m], t[m])
            rows.append(dict(method=name, kind=kind, seeds=n_seeds, scope=scope, n=int(m.sum()), macro_f1=mf,
                             **{f"f1_{k}": v for k, v in zip(K, f1)}))

    for meth, seeds in sorted(R.items()):
        for s in sorted(seeds):                       # per-seed (to report the usual mean ± SD)
            D = seeds[s][0]
            add(f"{meth} [seed {s}]", "single", D[["prompt_id", "source"]], *arrays(D), 1)
        if len(seeds) >= 2:
            add(f"{meth} [ens]", "ens", *ensemble(seeds), len(seeds))
    # fusions: every CodeBERT-family method x the TF-IDF baseline that saw the same extra data
    enc = ("codebert", "unixcoder", "graphcodebert")
    for meth, seeds in sorted(R.items()):
        if not meth.startswith(enc):
            continue
        opts = set(meth.split("+")[1:])
        partner = "tfidf" + ("+pool" if "pool" in opts else "") + ("+pst" if "pst" in opts else "")
        if partner not in R:
            continue
        common = [s for s in sorted(seeds) if s in R[partner] and seeds[s][1] is not None and R[partner][s][1] is not None]
        if not common:
            continue
        fused = {}
        for s in common:
            F, y, p, t = fuse_seed(seeds[s], R[partner][s], "pst" in opts)
            add(f"{meth} & {partner} [seed {s}]", "fuse", F, y, p, t, 1)
            fused[s] = (F.assign(**{f"y_{k}": y[:, j] for j, k in enumerate(K)},
                                 **{f"p_{k}": p[:, j] for j, k in enumerate(K)},
                                 **{f"t_{k}": t[:, j] for j, k in enumerate(K)}), None)
        if len(fused) >= 2:
            add(f"{meth} & {partner} [ens]", "fuse ens", *ensemble(fused), len(fused))

    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(a.out, "ensemble_per_seed.csv"), index=False, lineterminator="\n")
    # summary: per-seed rows -> mean ± SD over seeds; ens rows as they are
    T["base"] = T["method"].str.replace(r" \[seed \d+\]$", "", regex=True)
    single = T[T.kind.isin(["single", "fuse"])].groupby(["scope", "base"]).agg(
        macro_f1=("macro_f1", "mean"), sd=("macro_f1", "std"), seeds=("seeds", "sum"),
        **{f"f1_{k}": (f"f1_{k}", "mean") for k in K}).reset_index()
    single["base"] = single["base"] + " [mean of seeds]"
    ens = T[T.kind.isin(["ens", "fuse ens"])].drop(columns="base").rename(columns={"method": "base"})[["scope", "base", "macro_f1", "seeds"] + [f"f1_{k}" for k in K]]
    ens["sd"] = np.nan
    S = pd.concat([single, ens], ignore_index=True)
    # bootstrap CIs for the ensembles over all prompts
    any_name = next(iter(preds))
    n = len(preds[any_name][0])
    idx = [rng.integers(0, n, n) for _ in range(B)]
    ci = {}
    for name, (F, y, p, t) in preds.items():
        if name.endswith("[ens]"):
            bs = boot(y, p, t, idx)
            ci[name] = (np.percentile(bs, 2.5), np.percentile(bs, 97.5), bs)
    L = ["# Seed ensembles, fusion and bootstrap CIs (all thresholds tuned on validation only)", "",
         f"Runs: {', '.join(a.runs)}", f"Labels: {a.labels}. Bootstrap: {B} resamples of the {n} test prompts.", ""]
    for scope in ("all", "coderEval", "swe-bench"):
        X = S[S.scope == scope].sort_values("macro_f1", ascending=False)
        if X.empty:
            continue
        L += [f"## {scope} (n = {int(T[T.scope == scope].n.max())})", "",
              "| Method | Macro-F1 | ± SD (seeds) | 95% CI (ens, all prompts) | F1 F/P/D/C |", "|---|---|---|---|---|"]
        for _, r in X.iterrows():
            c = ci.get(r.base) if scope == "all" else None
            L.append(f"| {r.base} | {r.macro_f1:.3f} | {'' if np.isnan(r.sd) else f'{r.sd:.3f}'} | "
                     f"{'' if c is None else f'{c[0]:.3f}–{c[1]:.3f}'} | " + "/".join(f"{r[f'f1_{k}']:.2f}" for k in K) + " |")
        L.append("")
    if a.main:
        main_e = f"{a.main} [ens]"
        if main_e in ci:
            L += [f"## Paired bootstrap: pre-declared main = {main_e} (all prompts)", "",
                  "| Compared with | Δ macro-F1 (main − other) | 95% CI | p (main not better) |", "|---|---|---|---|"]
            bm = ci[main_e][2]
            Fm, ym, pm, tm = preds[main_e]
            for other, (_, _, bo) in sorted(ci.items()):
                if other == main_e:
                    continue
                Fo = preds[other][0]
                if list(Fo["prompt_id"]) != list(Fm["prompt_id"]):
                    continue
                d = bm - bo
                obs = macro(ym, pm, tm)[0] - macro(*preds[other][1:])[0]
                L.append(f"| {other} | {obs:+.3f} | {np.percentile(d, 2.5):+.3f} to {np.percentile(d, 97.5):+.3f} | {np.mean(d <= 0):.3f} |")
            L.append("")
        else:
            L += [f"(main method '{a.main}' has no seed ensemble in these runs)", ""]
    open(os.path.join(a.out, "ensemble_report.md"), "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
