"""Paste files for labelling the 724 SWE-bench pool issues (data/stage1_swepool_prompts.csv) with the
FROZEN v3.2 rules, in exactly the chat format used for the 301 real, 530 synthetic and 1,090 pool prompts.

Blinded: only the rules and the issue text (no instance id, no repository name beyond what the issue says).
Order shuffled (seed 71). Issues are long, so batches are cut by size (--max-chars of prompt text per batch).
Writes, under experiments/stage1_relabel/claude_chat/swepool/:
  swepool_batch{N}_v3_2.txt        one file to paste into each chat (Opus, ChatGPT Thinking, Gemini)
  swepool_batch{N}_item_map.csv    item (W0001..) -> prompt_id, for import_chat_labels.py
  swepool_item_map.csv             all items

Run:  python experiments/stage1_relabel/build_swe_batches.py [--max-chars 70000]
"""
import argparse, hashlib, os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RULES = os.path.join(HERE, "rules_v3_2_FROZEN.txt")
SRC = os.path.join(ROOT, "data", "stage1_swepool_prompts.csv")
OUTD = os.path.join(HERE, "claude_chat", "swepool")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-chars", type=int, default=70000)
    a = ap.parse_args()
    want = open(RULES.replace(".txt", ".sha256")).read().split()[0]
    assert hashlib.sha256(open(RULES, "rb").read()).hexdigest() == want, "frozen rules changed"
    want = open(SRC + ".sha256").read().split()[0]
    assert hashlib.sha256(open(SRC, "rb").read()).hexdigest() == want, "SWE pool file changed"
    rules = open(RULES, encoding="utf-8").read().split("Respond with ONLY one JSON object")[0].rstrip()

    d = pd.read_csv(SRC)
    real = pd.read_csv(os.path.join(ROOT, "data", "stage1_labels_v3_2_majority.csv"))
    assert d["prompt_id"].is_unique and not set(d["prompt_id"]) & set(real["prompt_id"])
    pool = pd.read_csv(os.path.join(ROOT, "data", "stage1_realpool_prompts.csv"))
    assert not set(d["prompt_id"]) & set(pool["prompt_id"])
    d = d.sample(frac=1, random_state=71).reset_index(drop=True)
    d["item"] = [f"W{i + 1:04d}" for i in range(len(d))]
    b, size, bs = 1, 0, []
    for n in d["prompt"].astype(str).str.len():
        if size and size + n > a.max_chars:
            b, size = b + 1, 0
        bs.append(b); size += n
    d["batch"] = bs
    os.makedirs(OUTD, exist_ok=True)
    d[["item", "prompt_id", "batch"]].assign(source="swe-pool").to_csv(
        os.path.join(OUTD, "swepool_item_map.csv"), index=False, lineterminator="\n")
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
        open(os.path.join(OUTD, f"swepool_batch{b}_v3_2.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
        x[["item", "prompt_id", "batch"]].assign(source="swe-pool").to_csv(
            os.path.join(OUTD, f"swepool_batch{b}_item_map.csv"), index=False, lineterminator="\n")
        print(f"batch {b}: {n} prompts {first}-{last}, {sum(len(s) for s in L) // 1000}k characters")


if __name__ == "__main__":
    main()
