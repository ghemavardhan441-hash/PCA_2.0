"""Per-prompt annotator vote counts (0-3 per ambiguity type) for every v3.2-labelled prompt.

Used only for the '+soft' training option of train_codebert_cv.py: a prompt's training target for a type
becomes votes/3 instead of the 0/1 majority. Validation, threshold tuning and test scoring keep the 0/1
majority labels. The script checks that votes >= 2 reproduces every frozen majority label exactly.

Sources (all three chat annotators, v3.2 frozen rules):
  real  301 prompts  outputs/stage1_relabel_v3_2/labels_majority.csv   (per-annotator columns)
  synth 530 prompts  outputs/stage1_relabel_v3_2_synth/raw/*.jsonl
  pool 1090 prompts  outputs/stage1_relabel_v3_2_pool/raw/*.jsonl
Writes data/stage1_v32_votes.csv (+ .sha256).
"""
import glob, hashlib, json, os
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
K = ["func", "param", "dep", "ctx"]
ANN = ["manual:claude-opus-5.5-chat", "manual:chatgpt-thinking-chat", "manual:gemini-chat-high-thinking"]
OUT = os.path.join(ROOT, "data", "stage1_v32_votes.csv")


def from_jsonl(folder):
    rows = {}
    for f in sorted(glob.glob(os.path.join(ROOT, folder, "raw", "*.jsonl"))):
        for line in open(f, encoding="utf-8"):
            j = json.loads(line)
            if j.get("error") or j.get("labels") is None:
                continue
            rows.setdefault(j["prompt_id"], {})[j["annotator"]] = j["labels"]
    out = []
    for pid, by in rows.items():
        assert set(by) == set(ANN), f"{folder}: {pid} has annotators {sorted(by)}"
        out.append({"prompt_id": pid, **{f"v_{k}": sum(int(by[a][k]) for a in ANN) for k in K}})
    return pd.DataFrame(out)


def main():
    M = pd.read_csv(os.path.join(ROOT, "outputs/stage1_relabel_v3_2/labels_majority.csv"))
    real = pd.DataFrame({"prompt_id": M["prompt_id"],
                         **{f"v_{k}": sum(M[f"{k}@{a}"].astype(int) for a in ANN) for k in K}})
    parts = [("real", real, "data/stage1_labels_v3_2_majority.csv"),
             ("synth", from_jsonl("outputs/stage1_relabel_v3_2_synth"), "data/stage1_synth530_labels_v3_2.csv"),
             ("pool", from_jsonl("outputs/stage1_relabel_v3_2_pool"), "data/stage1_realpool_labels_v3_2.csv")]
    allv = []
    for name, V, frozen in parts:
        F = pd.read_csv(os.path.join(ROOT, frozen)).set_index("prompt_id")
        V = V[V.prompt_id.isin(F.index)].copy()
        assert len(V) == len(F), f"{name}: {len(V)} vote rows vs {len(F)} frozen labels"
        for k in K:
            bad = ((V[f"v_{k}"] >= 2).astype(int).values != F.loc[V.prompt_id, k].astype(int).values).sum()
            assert bad == 0, f"{name}: {bad} prompts where votes>=2 differ from the frozen {k} label"
        V.insert(1, "set", name)
        allv.append(V)
        print(f"{name}: {len(V)} prompts, votes reproduce the frozen majority labels")
    A = pd.concat(allv, ignore_index=True)
    assert A.prompt_id.is_unique
    A.to_csv(OUT, index=False, lineterminator="\n")
    h = hashlib.sha256(open(OUT, "rb").read()).hexdigest()
    open(OUT + ".sha256", "w", newline="\n").write(f"{h}  {os.path.basename(OUT)}\n")
    split = {k: (A[f"v_{k}"].isin([1, 2])).mean().round(3) for k in K}
    print(f"wrote {OUT} ({len(A)} prompts, sha256 {h[:16]}); share of split votes (1 or 2 of 3): {split}")


if __name__ == "__main__":
    main()
