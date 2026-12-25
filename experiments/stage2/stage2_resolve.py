"""Stage 2: repository context localization and resolution (leak-free rerun).

Same method as the submitted pipeline: for every detected ambiguity t of a requirement P, query = P[:1500] + a type-specific
phrase, encoded with UniXcoder (mean pooling, L2-normalised, identical to the cached repository index); the most similar
repository chunk r*_t is retrieved by cosine similarity, and t is repository-supported iff sim >= theta (0.45).

Changes vs the submitted run (both are leak fixes):
  1. Detections come from Stage 1's OUT-OF-FOLD predictions (no requirement is scored by a detector that saw it).
  2. The target function is MASKED from the repository index for its own task: every chunk that contains the target's
     definition in its own file, or that shares >= 3 non-trivial lines with the target's reference code (anywhere in the
     repository), is excluded before retrieval. The submitted run returned the target function itself in 45% of snippets.
Scope: the 464 CoderEval requirement rows (the population of the end-to-end evaluation).

    python -I experiments/stage2/stage2_resolve.py --index <dir with repo_chunks.pkl, repo_embeddings.pkl> \
        --benchmark path/to/CoderEval4Python.json
"""
import argparse, json, os, pickle, re, sys, time
import numpy as np, pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
K = ["func", "param", "dep", "ctx"]
THETA = 0.45
ALPHA, BETA = 0.6, 0.4
TEMPLATES = {  # unchanged from the submitted pipeline
    "func": "function behavior specification return value expected output what does this function do edge cases",
    "param": "parameter type format range input argument definition data type expected values constraints",
    "dep": "import dependency external function class module helper utility library required package",
    "ctx": "project configuration convention standard format repository codebase context setting custom class structure",
}


class Encoder:
    def __init__(self, name="microsoft/unixcoder-base", max_len=512):
        self.tok = AutoTokenizer.from_pretrained(name); self.m = AutoModel.from_pretrained(name).eval(); self.max_len = max_len

    @torch.no_grad()
    def __call__(self, texts, bs=16):
        out = []
        for i in range(0, len(texts), bs):
            b = self.tok(texts[i:i + bs], padding=True, truncation=True, max_length=self.max_len, return_tensors="pt")
            h = self.m(**b).last_hidden_state; msk = b["attention_mask"].unsqueeze(-1).float()
            e = (h * msk).sum(1) / msk.sum(1).clamp(min=1e-9)
            out.append(torch.nn.functional.normalize(e, dim=-1).numpy())
        return np.vstack(out)


def sig_lines(code):
    return {re.sub(r"\s+", " ", l).strip() for l in code.split("\n") if len(l.strip()) >= 16 and not l.strip().startswith(("#", '"""', "'''"))}


def mask_for(task, chunks):
    """Boolean mask of chunks that reveal the target function (to be excluded)."""
    name, fpath = task["name"], task["file_path"].replace("\\", "/")
    sig = re.compile(r"def\s+" + re.escape(name) + r"\s*\(")
    tl = sig_lines(task["code"] if isinstance(task["code"], str) else "\n".join(task["code"]))
    need = min(3, max(1, len(tl)))
    bad = np.zeros(len(chunks), bool)
    for i, c in enumerate(chunks):
        same = c["file"].replace("\\", "/").endswith(fpath) or fpath.endswith(c["file"].replace("\\", "/"))
        if same and sig.search(c["chunk"]):
            bad[i] = True; continue
        if tl and len(tl & sig_lines(c["chunk"])) >= need:
            bad[i] = True
    return bad


def rank_and_cascade(s, tau, I, k=3):
    det = [j for j in range(4) if s[j] >= tau[j]]
    order = sorted(det, key=lambda j: ALPHA * s[j] + BETA * sum(I[j, o] for o in det if o != j), reverse=True)
    return order


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True); ap.add_argument("--benchmark", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "stage2"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    C = pickle.load(open(os.path.join(a.index, "repo_chunks.pkl"), "rb"))
    EM = pickle.load(open(os.path.join(a.index, "repo_embeddings.pkl"), "rb"))
    ce = {r["_id"]: r for r in json.load(open(a.benchmark, encoding="utf-8"))["RECORDS"]}
    rows = pd.read_csv(os.path.join(ROOT, "data", "stage1_v32_detector_oof_codereval_rows.csv"))
    I = np.load(os.path.join(ROOT, "data", "stage1_influence_matrix_v3_2_norm.npy"))
    ann = pd.read_excel(os.path.join(ROOT, "data", "annotations_LABELED.xlsx"))
    enc = Encoder()

    # sanity: our encoder reproduces the cached index embeddings
    rp = "neo4j/neo4j-python-driver"; probe = enc([c["chunk"] for c in C[rp][:8]])
    agree = float((probe * EM[rp][:8]).sum(1).min())
    print(f"encoder check: min cosine vs cached index = {agree:.4f}")
    assert agree > 0.99, "query encoder does not match the cached repository index"

    masks = {}
    for sid in rows.sample_id.unique():
        t = ce[sid]; ch = C.get(t["project"])
        masks[sid] = mask_for(t, ch) if ch is not None else None

    out, recs = {}, []
    queries, qmeta = [], []
    for _, r in rows.iterrows():
        s = np.array([r[f"p_{k}"] for k in K]); tau = np.array([r[f"t_{k}"] for k in K])
        order = rank_and_cascade(s, tau, I)
        prompt = str(ann.loc[r["row"], "prompt"])
        for j in order:
            queries.append(f"{prompt[:1500]} {TEMPLATES[K[j]]}"); qmeta.append((r["row"], j, s[j]))
        out[str(r["row"])] = {"repo": r["project"], "sample_id": r["sample_id"], "llm": r["llm"],
                              "priority_order": [K[j] for j in order], "A_res": {}, "A_unres": {}}
    print(f"{len(rows)} rows, {len(queries)} detected ambiguity instances; encoding queries ...")
    Q = enc(queries)
    masked_total = 0
    for qi, (row, j, score) in enumerate(qmeta):
        o = out[str(row)]; repo = o["repo"]; sid = o["sample_id"]; k = K[j]
        if repo not in C:
            o["A_unres"][k] = {"score": float(score), "max_similarity": None, "reason": "repository_not_indexed"}
            recs.append(dict(row=row, sample_id=sid, llm=o["llm"], type=k, sim=np.nan, sim_unmasked=np.nan, resolved=0, indexed=0,
                             unmasked_top_is_target=0))
            continue
        sims = EM[repo] @ Q[qi]
        top_unmasked = int(np.argmax(sims))
        m = masks[sid]; sims_m = np.where(m, -np.inf, sims); masked_total += int(m.sum())
        b = int(np.argmax(sims_m)); best = float(sims_m[b]); ch = C[repo][b]
        res = best >= THETA
        entry = {"score": float(score), "max_similarity": best, "snippet_file": ch["file"], "snippet_code": ch["chunk"],
                 "reason": "context_sufficient" if res else "context_insufficient"}
        (o["A_res"] if res else o["A_unres"])[k] = entry if res else {kk: entry[kk] for kk in ("score", "max_similarity", "reason")} | {"best_file": ch["file"]}
        recs.append(dict(row=row, sample_id=sid, llm=o["llm"], type=k, sim=best, sim_unmasked=float(sims[top_unmasked]), resolved=int(res),
                         indexed=1, unmasked_top_is_target=int(m[top_unmasked]), snippet_file=ch["file"]))
    R = pd.DataFrame(recs)
    json.dump(out, open(os.path.join(a.out, "stage2_resolved_snippets.json"), "w", encoding="utf-8"), indent=1)
    R.to_csv(os.path.join(a.out, "stage2_instances.csv"), index=False)

    # leak check on everything that will be injected into prompts
    leaks = 0
    for o in out.values():
        t = ce[o["sample_id"]]; sig = re.compile(r"def\s+" + re.escape(t["name"]) + r"\s*\(")
        tl = sig_lines(t["code"] if isinstance(t["code"], str) else "\n".join(t["code"]))
        for e in o["A_res"].values():
            same = e["snippet_file"].replace("\\", "/").endswith(t["file_path"])
            if (same and sig.search(e["snippet_code"])) or (tl and len(tl & sig_lines(e["snippet_code"])) >= min(3, len(tl))):
                leaks += 1
    print(f"done in {time.time() - t0:.0f}s; injected snippets that reveal the target: {leaks}")
    print(f"instances whose unmasked top hit WAS the target (what the old run would have injected): "
          f"{int(R.unmasked_top_is_target.sum())} of {int(R.indexed.sum())} indexed")
    json.dump({"leaks_after_masking": leaks, "unmasked_top_is_target": int(R.unmasked_top_is_target.sum()),
               "instances": len(R), "indexed": int(R.indexed.sum())}, open(os.path.join(a.out, "leak_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
