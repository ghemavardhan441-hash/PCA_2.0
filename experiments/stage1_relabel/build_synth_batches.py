"""Paste files for labelling the 530 synthetic training prompts with the FROZEN v3.2 rules,
in the same chat format as the 301 real prompts (rest_batch*_v3_2.txt).

Blinded: the files contain only the rules and the prompt text (no old or generator labels).
Order is shuffled (seed 53) so prompts made from the same template are not next to each other.
Writes, under experiments/stage1_relabel/claude_chat/synth/:
  synth_batch{N}_v3_2.txt        one file to paste into each chat (Opus, ChatGPT Thinking, Gemini)
  synth_batch{N}_item_map.csv    item (S001..) -> prompt_id, for import_chat_labels.py
  synth_item_map.csv             all items
and data/stage1_synth530_prompts.csv (prompt_id, prompt, old generator labels) for training.

Run:  python experiments/stage1_relabel/build_synth_batches.py [--per-batch 89]
"""
import argparse, hashlib, json, os, re
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RULES = os.path.join(HERE, "rules_v3_2_FROZEN.txt")
SRC = os.path.join(ROOT, "data", "augmented_all_combined.json")
OUTD = os.path.join(HERE, "claude_chat", "synth")


def norm(t):
    return re.sub(r"\s+", " ", str(t)).strip()


def sha(t):
    return hashlib.sha256(t.encode("utf-8")).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-batch", type=int, default=89)
    a = ap.parse_args()
    rules_txt = open(RULES, encoding="utf-8").read()
    want = open(RULES.replace(".txt", ".sha256")).read().split()[0]
    assert hashlib.sha256(rules_txt.encode("utf-8")).hexdigest().startswith(want[:16]) or \
        hashlib.sha256(open(RULES, "rb").read()).hexdigest() == want, "frozen rules changed"
    rules = rules_txt.split("Respond with ONLY one JSON object")[0].rstrip()

    d = pd.DataFrame(json.load(open(SRC, encoding="utf-8")))
    d["prompt_id"] = d["prompt"].map(lambda t: sha(norm(t)))
    assert d["prompt_id"].is_unique, "duplicate synthetic prompts"
    real = pd.read_csv(os.path.join(ROOT, "data", "stage1_labels_v3_2_majority.csv"))
    assert not set(d["prompt_id"]) & set(real["prompt_id"]), "a synthetic prompt equals a real one"
    d = d.sample(frac=1, random_state=53).reset_index(drop=True)
    d["item"] = [f"S{i + 1:03d}" for i in range(len(d))]
    d["batch"] = d.index // a.per_batch + 1
    os.makedirs(OUTD, exist_ok=True)
    d[["item", "prompt_id", "batch"]].assign(source="synthetic").to_csv(
        os.path.join(OUTD, "synth_item_map.csv"), index=False, lineterminator="\n")
    d.rename(columns={k: f"gen_{k}" for k in ("func", "param", "dep", "ctx")})[
        ["prompt_id", "prompt", "gen_func", "gen_param", "gen_dep", "gen_ctx"]].to_csv(
        os.path.join(ROOT, "data", "stage1_synth530_prompts.csv"), index=False, lineterminator="\n")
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
        open(os.path.join(OUTD, f"synth_batch{b}_v3_2.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
        x[["item", "prompt_id", "batch"]].assign(source="synthetic").to_csv(
            os.path.join(OUTD, f"synth_batch{b}_item_map.csv"), index=False, lineterminator="\n")
        print(f"batch {b}: {n} prompts {first}-{last}, {sum(len(s) for s in L)//1000}k characters")


if __name__ == "__main__":
    main()
