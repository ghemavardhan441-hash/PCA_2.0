"""Paste files for labelling the 1,090 new real pool prompts (data/stage1_realpool_prompts.csv) with the
FROZEN v3.2 rules, in exactly the chat format used for the 301 real and 530 synthetic prompts.

Blinded: only the rules and the prompt text. Order shuffled (seed 61) so docstrings from the same file
are not next to each other. Writes, under experiments/stage1_relabel/claude_chat/pool/:
  pool_batch{N}_v3_2.txt        one file to paste into each chat (Opus, ChatGPT Thinking, Gemini)
  pool_batch{N}_item_map.csv    item (Q0001..) -> prompt_id, for import_chat_labels.py
  pool_item_map.csv             all items

Run:  python experiments/stage1_relabel/build_pool_batches.py [--per-batch 110]
"""
import argparse, hashlib, os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RULES = os.path.join(HERE, "rules_v3_2_FROZEN.txt")
SRC = os.path.join(ROOT, "data", "stage1_realpool_prompts.csv")
OUTD = os.path.join(HERE, "claude_chat", "pool")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-batch", type=int, default=110)
    a = ap.parse_args()
    want = open(RULES.replace(".txt", ".sha256")).read().split()[0]
    assert hashlib.sha256(open(RULES, "rb").read()).hexdigest() == want, "frozen rules changed"
    want = open(SRC + ".sha256").read().split()[0]
    assert hashlib.sha256(open(SRC, "rb").read()).hexdigest() == want, "pool file changed"
    rules = open(RULES, encoding="utf-8").read().split("Respond with ONLY one JSON object")[0].rstrip()

    d = pd.read_csv(SRC)
    real = pd.read_csv(os.path.join(ROOT, "data", "stage1_labels_v3_2_majority.csv"))
    assert d["prompt_id"].is_unique and not set(d["prompt_id"]) & set(real["prompt_id"])
    d = d.sample(frac=1, random_state=61).reset_index(drop=True)
    d["item"] = [f"Q{i + 1:04d}" for i in range(len(d))]
    d["batch"] = d.index // a.per_batch + 1
    os.makedirs(OUTD, exist_ok=True)
    d[["item", "prompt_id", "batch"]].assign(source="pool").to_csv(
        os.path.join(OUTD, "pool_item_map.csv"), index=False, lineterminator="\n")
    for b, x in d.groupby("batch"):
        n, first, last = len(x), x["item"].iloc[0], x["item"].iloc[-1]
        L = [rules, "", "TASK",
             f'Below are {n} code-generation prompts, each starting with a line "### {first}", ... Label every prompt '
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
        open(os.path.join(OUTD, f"pool_batch{b}_v3_2.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
        x[["item", "prompt_id", "batch"]].assign(source="pool").to_csv(
            os.path.join(OUTD, f"pool_batch{b}_item_map.csv"), index=False, lineterminator="\n")
        print(f"batch {b}: {n} prompts {first}-{last}, {sum(len(s) for s in L) // 1000}k characters")


if __name__ == "__main__":
    main()
