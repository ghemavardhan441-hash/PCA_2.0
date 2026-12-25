"""Targeted extra TRAINING data for Parametric ambiguity: SWE-bench issues from repositories OTHER than Django.

Why: in the 724-issue Django pool only 3 issues are Parametric (0.4%), so the detector cannot learn the type for
SWE-bench-style text. Parametric issues are mostly requests to add or change a parameter/option, so we screen the
non-Django issues of the same SWE-bench test split for that pattern and label only the candidates.

  * source: data/external/swebench_test_*/test-0.parquet (checksum checked), repo != django/django
  * the 109 SWE-bench test prompts are all Django, so no test issue (and no test file) can be in this pool
  * screen (fixed in advance, deterministic): problem statement of 100-6000 characters AND
      (a) first line names adding/allowing/supporting an option, parameter, argument or keyword, and the body
          mentions parameter/argument/option at least twice; OR
      (b) one of a few strict phrases about an unclear/new parameter (see STRICT below)
  * the screen only chooses WHICH issues get labelled; the labels come from the same 3 models with the FROZEN v3.2
    rules, blinded, exactly like every other set. Selection is biased towards Parametric by design, so this set is
    used for training only and reported as targeted sampling.
Writes data/stage1_swexrepo_prompts.csv (+ .sha256) and paste files under claude_chat/swexrepo/.

    python -I experiments/stage1_relabel/build_swe_xrepo_pool.py [--max-chars 70000]
"""
import argparse, glob, hashlib, os, re
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RULES = os.path.join(HERE, "rules_v3_2_FROZEN.txt")
OUT = os.path.join(ROOT, "data", "stage1_swexrepo_prompts.csv")
OUTD = os.path.join(HERE, "claude_chat", "swexrepo")

TITLE = re.compile(r"\b(add|allow|support|accept|option|parameter|param|argument|kwarg|keyword|expose|configurable|customi[sz]e)\b", re.I)
BODY = re.compile(r"\b(parameter|argument|kwarg|keyword argument|option)s?\b", re.I)
STRICT = [re.compile(p, re.I | re.S) for p in [
    r"\bparam(eter)?s?\b.{0,60}\b(unclear|ambiguous|meaning|semantics|interpret|undocumented|not documented|confusing|inconsistent)",
    r"\b(unclear|ambiguous|confusing|inconsistent|undocumented)\b.{0,60}\b(param(eter)?|argument|kwarg|keyword)",
    r"\b(should|does|can) (the )?(param(eter)?|argument|kwarg|keyword)\b.{0,40}\b(accept|be|mean|allow)",
    r"\b(accept|accepts|support|supports|allow|allows)\b.{0,30}\b(a |an )?(list|tuple|string|str|float|int|array|dict|callable|none|path|scalar)s?\b.{0,40}\b(param(eter)?|argument|kwarg|as well|too|instead)",
    r"\bwhat (should|does)\b.{0,40}\b(param(eter)?|argument|value|kwarg)\b.{0,30}\bmean",
    r"\b(units?|dtype|format|type) of (the )?(param(eter)?|argument|input|value)",
    r"\bnew (param(eter)?|argument|kwarg|keyword|option)\b",
    r"\badd (a |an )?(new )?(param(eter)?|argument|kwarg|keyword|option)\b"]]


def files(patch):
    return ";".join(sorted(set(re.findall(r"^diff --git a/(\S+) b/", str(patch), flags=re.M))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-chars", type=int, default=70000)
    a = ap.parse_args()
    want = open(RULES.replace(".txt", ".sha256")).read().split()[0]
    assert hashlib.sha256(open(RULES, "rb").read()).hexdigest() == want, "frozen rules changed"
    rules = open(RULES, encoding="utf-8").read().split("Respond with ONLY one JSON object")[0].rstrip()
    pq = sorted(glob.glob(os.path.join(ROOT, "data", "external", "swebench_test_*", "test-0.parquet")))[-1]
    want = open(pq + ".sha256").read().split()[0]
    assert hashlib.sha256(open(pq, "rb").read()).hexdigest() == want, "SWE-bench file changed"

    T = pd.read_parquet(pq, columns=["instance_id", "repo", "problem_statement", "patch"])
    T = T[(T.repo != "django/django") & T.problem_statement.str.len().between(100, 6000)].copy()
    first = T.problem_statement.str.split("\n").str[0]
    a_ = first.map(lambda s: bool(TITLE.search(s))) & T.problem_statement.map(lambda s: len(BODY.findall(s)) >= 2)
    b_ = T.problem_statement.map(lambda s: any(r.search(s) for r in STRICT))
    T = T[a_ | b_].copy()
    T["prompt_id"] = T.instance_id.map(lambda i: "swex_" + hashlib.sha256(i.encode()).hexdigest()[:12])
    T["source"] = "swe-xrepo"
    T["files"] = T.patch.map(files)
    T = T.rename(columns={"problem_statement": "prompt"})[["prompt_id", "instance_id", "repo", "source", "files", "prompt"]]
    T = T.sort_values("instance_id").reset_index(drop=True)
    assert T.prompt_id.is_unique
    for f in ["stage1_swepool_prompts.csv", "stage1_realpool_prompts.csv", "stage1_labels_v3_2_majority.csv"]:
        assert not set(T.prompt_id) & set(pd.read_csv(os.path.join(ROOT, "data", f)).prompt_id), f
    T.to_csv(OUT, index=False, lineterminator="\n")
    open(OUT + ".sha256", "w", newline="\n").write(hashlib.sha256(open(OUT, "rb").read()).hexdigest() + "  " + os.path.basename(OUT) + "\n")
    print(f"{len(T)} candidates ({(a_ & ~b_).sum()} by title rule only, {(b_ & ~a_).sum()} strict only, {(a_ & b_).sum()} both)")
    print(T.repo.value_counts().to_string())

    d = T.sample(frac=1, random_state=73).reset_index(drop=True)
    d["item"] = [f"X{i + 1:04d}" for i in range(len(d))]
    b, size, bs = 1, 0, []
    for n in d["prompt"].astype(str).str.len():
        if size and size + n > a.max_chars:
            b, size = b + 1, 0
        bs.append(b); size += n
    d["batch"] = bs
    os.makedirs(OUTD, exist_ok=True)
    d[["item", "prompt_id", "batch"]].assign(source="swe-xrepo").to_csv(
        os.path.join(OUTD, "swexrepo_item_map.csv"), index=False, lineterminator="\n")
    for b, x in d.groupby("batch"):
        n, first, last = len(x), x["item"].iloc[0], x["item"].iloc[-1]
        L = [rules, "", "TASK",
             f'Below are {n} code-generation prompts (issue reports about an existing project), each starting with a line "### {first}", ... Label every prompt '
             "independently, using only its own text and the rules above. Apply the core test to each type separately. "
             "Do not let earlier prompts influence later ones, and do not look for patterns across the list.", "",
             "OUTPUT",
             f"Reply with exactly {n} lines and nothing else (no introduction, no markdown fences, no summary). "
             f"One JSON object per line, in order {first} to {last}:",
             f'{{"id": "{first}", "func": 0 or 1, "param": 0 or 1, "dep": 0 or 1, "ctx": 0 or 1, '
             '"why": "one short phrase for each type marked 1"}', "", "PROMPTS", ""]
        for r in x.itertuples():
            L += [f"### {r.item}", str(r.prompt).strip(), ""]
        L.append(f"### END ({n} prompts). Now reply with the {n} JSON lines, one per line.")
        open(os.path.join(OUTD, f"swexrepo_batch{b}_v3_2.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
        x[["item", "prompt_id", "batch"]].assign(source="swe-xrepo").to_csv(
            os.path.join(OUTD, f"swexrepo_batch{b}_item_map.csv"), index=False, lineterminator="\n")
        print(f"batch {b}: {n} prompts {first}-{last}, {sum(len(s) for s in L) // 1000}k characters")


if __name__ == "__main__":
    main()
