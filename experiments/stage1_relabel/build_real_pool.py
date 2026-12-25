"""Build a pool of NEW real prompts for training only: docstrings of the other functions in the
CoderEval project files (same 43 projects and style as the 192 CoderEval test prompts).

Rules (fixed before labelling):
  * the 230 CoderEval task functions themselves are never in the pool;
  * a pool docstring that is a near-duplicate of any of the 301 evaluation prompts
    (TF-IDF cosine >= 0.8 on word 1-2 grams) is dropped;
  * duplicates inside the pool are dropped (same normalised text);
  * 20 <= length <= 2000 characters;
  * every pool prompt keeps its file as "block". The trainer drops, per outer fold, every pool prompt
    from a file that contains a test prompt of that fold, so no test task's own file is in training.

Writes
  data/stage1_realpool_prompts.csv      prompt_id, source, project, file_path, func_name, block, prompt
  data/stage1_v32_prompt_blocks.csv     prompt_id -> block for the 301 evaluation prompts (CoderEval only)

Run:  python experiments/stage1_relabel/build_real_pool.py --codereval C:/path/CoderEval4Python.json
"""
import argparse, ast, hashlib, json, os, re, sys
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
EVAL = os.path.join(ROOT, "data", "stage1_labels_v3_2_majority.csv")


def norm(t):
    return re.sub(r"\s+", " ", str(t)).strip()


def sha(t):
    return hashlib.sha256(t.encode("utf-8")).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codereval", required=True, help="CoderEval4Python.json")
    ap.add_argument("--sim", type=float, default=0.8)
    a = ap.parse_args()
    sys.path.insert(0, HERE)
    import train_codebert_cv as T          # gives the 301 prompts with their text
    W, _ = T.load()
    recs = json.load(open(a.codereval, encoding="utf-8"))["RECORDS"]
    task_keys = {(x["project"], x["file_path"], x["name"]) for x in recs}

    # 1. which file does each CoderEval evaluation prompt come from
    by_text = {}
    for x in recs:
        for f in ("docstring", "human_label"):
            if norm(x[f]):
                by_text.setdefault(norm(x[f]).lower(), f"{x['project']}::{x['file_path']}")
    task_txt = [x["docstring"] + " " + x["human_label"] for x in recs]
    tv = TfidfVectorizer().fit(task_txt + list(W["text"]))
    TM = tv.transform(task_txt)
    blocks = []
    for r in W.itertuples():
        b = by_text.get(norm(r.text).lower()) if r.source == "coderEval" else None
        if b is None and r.source == "coderEval":     # fall back to the most similar task (checked by hand: 6 prompts)
            s = cosine_similarity(tv.transform([r.text]), TM)[0]
            i = int(s.argmax())
            b = f"{recs[i]['project']}::{recs[i]['file_path']}" if s[i] >= 0.5 else None
        blocks.append({"prompt_id": r.prompt_id, "source": r.source, "block": b})
    B = pd.DataFrame(blocks)
    ce = B[B.source == "coderEval"]
    print(f"evaluation prompts mapped to a CoderEval file: {ce.block.notna().sum()}/{len(ce)}")

    # 2. every other documented function in those files
    files = {(x["project"], x["file_path"]): x["file_content"] for x in recs}
    rows = []
    for (p, fp), src in files.items():
        for n in ast.walk(ast.parse(src)):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and (p, fp, n.name) not in task_keys:
                d = ast.get_docstring(n)
                if d and 20 <= len(d.strip()) <= 2000:
                    rows.append({"project": p, "file_path": fp, "func_name": n.name, "block": f"{p}::{fp}", "prompt": d.strip()})
    P = pd.DataFrame(rows)
    n0 = len(P)
    P["key"] = P["prompt"].map(lambda t: norm(t).lower())
    P = P.drop_duplicates("key")
    n1 = len(P)
    # 3. drop near-duplicates of any evaluation prompt
    v = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(list(W["text"]) + list(P["prompt"]))
    S = cosine_similarity(v.transform(P["prompt"]), v.transform(W["text"])).max(axis=1)
    P = P[S < a.sim].copy()
    eval_keys = {norm(t).lower() for t in W["text"]}
    P = P[~P["key"].isin(eval_keys)]
    P["prompt_id"] = P["key"].map(sha)
    P["source"] = "coderEval-pool"
    P = P[["prompt_id", "source", "project", "file_path", "func_name", "block", "prompt"]].sort_values("prompt_id")
    print(f"documented non-task functions: {n0}; after dedupe: {n1}; after dropping near-duplicates "
          f"of the 301 (cosine >= {a.sim}): {len(P)}")
    print(f"projects: {P.project.nunique()}, files: {P.block.nunique()}; length median "
          f"{int(P.prompt.str.len().median())} chars (CoderEval eval prompts: "
          f"{int(W[W.source == 'coderEval'].text.str.len().median())})")
    out = os.path.join(ROOT, "data", "stage1_realpool_prompts.csv")
    P.to_csv(out, index=False, lineterminator="\n")
    B.to_csv(os.path.join(ROOT, "data", "stage1_v32_prompt_blocks.csv"), index=False, lineterminator="\n")
    for f in (out,):
        open(f + ".sha256", "w").write(hashlib.sha256(open(f, "rb").read()).hexdigest() + "  " + os.path.basename(f) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
