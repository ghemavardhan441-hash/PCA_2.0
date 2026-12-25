"""SWE-bench training pool: extra Django issue reports from the SWE-bench test split, TRAINING ONLY.

Source: Hugging Face princeton-nlp/SWE-bench, test split (data/external/swebench_test_*/test-0.parquet, checksum
recorded next to it). The paper's SWE-bench-NF set is 111 Django issues of that split (CoT-Eval release); our
109 SWE-bench test prompts are those issues' problem statements.

  * pool = Django issues of the split that are NOT among the 111, with a non-empty problem statement of at most
    --max-chars characters (the prompt text is the problem statement, exactly as for the test prompts)
  * for leak protection, the files each issue's gold patch edits are recorded, for the pool AND for the 109 test
    prompts; train_codebert_cv.py drops, per outer fold, every pool issue that edits a file edited by a test
    issue of that fold
Writes data/stage1_swepool_prompts.csv and data/stage1_v32_swe_test_files.csv (each + .sha256).

    python experiments/stage1_relabel/build_swe_pool.py [--max-chars 6000]
"""
import argparse, difflib, glob, hashlib, json, os, re
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
COT = os.path.join(os.path.dirname(ROOT), "BTP_PCA_finel", "CoT-Eval", "LLM_gen_CoT_results",
                   "SWE-bench-NF_o1-2024-12-17_solutions_final.jsonl")
OUT = os.path.join(ROOT, "data", "stage1_swepool_prompts.csv")
OUT_TEST = os.path.join(ROOT, "data", "stage1_v32_swe_test_files.csv")


def norm(s):
    return re.sub(r"\s+", " ", str(s)).strip()


def files(patch):
    return sorted(set(re.findall(r"^diff --git a/(\S+) b/", str(patch), flags=re.M)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-chars", type=int, default=6000)
    a = ap.parse_args()
    pq = sorted(glob.glob(os.path.join(ROOT, "data", "external", "swebench_test_*", "test-0.parquet")))[-1]
    want = open(pq + ".sha256").read().split()[0]
    assert hashlib.sha256(open(pq, "rb").read()).hexdigest() == want, "SWE-bench file changed"
    T = pd.read_parquet(pq)
    T["files"] = T["patch"].map(files)
    cot = {json.loads(l)["instance_id"] for l in open(COT, encoding="utf-8") if l.strip()}
    assert len(cot) == 111 and cot <= set(T.instance_id)

    # map our 109 SWE-bench test prompts to their instance ids (exact text, else closest among the 111)
    P = pd.read_csv(os.path.join(ROOT, "outputs", "stage1_relabel_v3_2", "prompts.csv"))
    S = P[P.source == "swe-bench"].copy()
    C = T[T.instance_id.isin(cot)]
    exact = {norm(t): i for i, t in zip(C.instance_id, C.problem_statement)}
    ids, how = [], []
    for txt in S.prompt:
        i = exact.get(norm(txt))
        if i is None:   # the corpus has a few lightly edited issue texts: same opening, unique among the 111
            pre = [j for j, t in zip(C.instance_id, C.problem_statement) if norm(t)[:60] == norm(txt)[:60]]
            assert len(pre) == 1, f"no unique match for {txt[:80]!r}: {pre}"
            i = pre[0]
            r = difflib.SequenceMatcher(None, norm(txt)[:1500], norm(C.set_index('instance_id').loc[i, 'problem_statement'])[:1500]).ratio()
            how.append(f"same opening, similarity {r:.2f}")
        else:
            how.append("exact")
        ids.append(i)
    S["instance_id"], S["match"] = ids, how
    # the corpus holds 4 issues twice (original and a lightly edited copy); such copies must share a task group
    G = pd.read_csv(os.path.join(ROOT, "data", "stage1_v32_cv_folds.csv")).set_index("prompt_id")["group"]
    assert (S.groupby("instance_id")["prompt_id"].apply(lambda x: G.loc[x].nunique()) == 1).all(), \
        "copies of one issue are in different task groups"
    S = S.merge(T[["instance_id", "files"]], on="instance_id")
    S.assign(files=S.files.map(";".join))[["prompt_id", "instance_id", "match", "files"]].to_csv(OUT_TEST, index=False, lineterminator="\n")
    open(OUT_TEST + ".sha256", "w", newline="\n").write(
        f"{hashlib.sha256(open(OUT_TEST, 'rb').read()).hexdigest()}  {os.path.basename(OUT_TEST)}\n")
    print(f"test prompts mapped: {len(S)} ({S.match.eq('exact').sum()} exact, {(~S.match.eq('exact')).sum()} closest-text)")

    # pool
    D = T[(T.repo == "django/django") & ~T.instance_id.isin(cot)].copy()
    D["prompt"] = D.problem_statement.astype(str).str.strip()
    n0 = len(D)
    D = D[(D.prompt.str.len() > 0) & (D.prompt.str.len() <= a.max_chars)]
    test_texts = {norm(t) for t in P.prompt}
    D = D[~D.prompt.map(norm).isin(test_texts)]
    D["prompt_id"] = D.instance_id.map(lambda s: "swe_" + hashlib.sha256(s.encode()).hexdigest()[:12])
    D["source"], D["project"] = "swe-pool", "django"
    D["files"] = D.files.map(";".join)
    D = D.sort_values("instance_id")[["prompt_id", "instance_id", "source", "project", "files", "prompt"]]
    D.to_csv(OUT, index=False, lineterminator="\n")
    h = hashlib.sha256(open(OUT, "rb").read()).hexdigest()
    open(OUT + ".sha256", "w", newline="\n").write(f"{h}  {os.path.basename(OUT)}\n")
    L = D.prompt.str.len()
    print(f"Django issues not in the 111: {n0}; kept {len(D)} (<= {a.max_chars} chars); chars median {int(L.median())}, "
          f"90th pct {int(L.quantile(.9))}, total {L.sum() // 1000}k; sha256 {h[:16]}")


if __name__ == "__main__":
    main()
