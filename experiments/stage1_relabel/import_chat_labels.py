"""Import labels that a chat model (e.g. Claude Opus 5.5 in a fresh chat) produced from
claude_chat/calibration_prompt_for_opus.txt, into the same cache format the relabel script uses.

The chat reply is expected to be one JSON object per line:
  {"id": "P01", "func": 0, "param": 1, "dep": 0, "ctx": 1, "why": "..."}
Items are mapped back to prompt_ids with claude_chat/calibration_item_map.csv.

Usage
  python experiments/stage1_relabel/import_chat_labels.py --reply path/to/opus_reply.txt
  then: python experiments/stage1_relabel/relabel_prompt_only.py --defs v2 \
          --ids data/stage1_relabel_calibration_ids.csv \
          --baseline data/stage1_relabel_v1_labels_majority.csv \
          --annotators manual:claude-opus-5.5-chat openai:<model> ...
"""
import argparse, datetime, json, os, re, shutil, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
KEYS = ["func", "param", "dep", "ctx"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reply", required=True, help="text file with the chat model's reply")
    ap.add_argument("--map", default=os.path.join(HERE, "claude_chat", "calibration_item_map.csv"))
    ap.add_argument("--annotator", default="manual:claude-opus-5.5-chat",
                    help="name recorded for this annotator; must start with 'manual:'")
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "stage1_relabel_v2"))
    a = ap.parse_args()
    assert a.annotator.startswith("manual:"), "annotator name must start with 'manual:'"
    m = pd.read_csv(a.map)
    item2pid = dict(zip(m["item"], m["prompt_id"]))
    text = open(a.reply, encoding="utf-8").read()
    # one narrow, logged repair: a missing opening quote before an item id, e.g. {"id": P01", ...}
    text, n_fixed = re.subn(r'("id"\s*:\s*)([A-Z]\d+")', r'\1"\2', text)
    if n_fixed:
        print(f"repaired {n_fixed} id(s) with a missing opening quote")
    # chat apps copied as markdown: a "\\" hard line break after each object and "\\_" for "_"
    text, n_br = re.subn(r"\}\s*\\\s*(?=\n|$)", "}", text)
    text, n_us = re.subn(r"\\_", "_", text)
    if n_br or n_us:
        print(f"removed markdown escapes: {n_br} line-break backslashes, {n_us} escaped underscores")
    # objects may be one per line or run together on one line ("}{"): split on object boundaries
    chunks = [c if c.startswith("{") else "{" + c for c in re.split(r"\}\s*(?=\{)", text)]
    chunks = [c if c.rstrip().endswith("}") else c + "}" for c in chunks]
    got, problems = {}, []
    for line in chunks:
        line = line.strip().strip("`").strip()
        i = line.find("{")
        if i < 0 or '"id"' not in line:
            continue
        line = line[i:line.rfind("}") + 1]
        try:
            d = json.loads(line)
            item = str(d["id"]).strip()
            lab = {k: int(d[k]) for k in KEYS}
            if any(v not in (0, 1) for v in lab.values()):
                raise ValueError("label not 0/1")
            if item not in item2pid:
                raise ValueError(f"unknown id {item}")
            if item in got:
                raise ValueError(f"duplicate id {item}")
            got[item] = (lab, str(d.get("why", ""))[:300])
        except Exception as e:      # noqa: BLE001
            problems.append(f"{line[:80]} -> {type(e).__name__}: {e}")
    missing = sorted(set(item2pid) - set(got))
    print(f"parsed {len(got)} of {len(item2pid)} items; missing {missing or 'none'}; bad lines {len(problems)}")
    for p in problems[:10]:
        print("  ", p)
    if missing or problems:
        sys.exit("Fix the reply (ask the chat for the missing/bad items) and import again.")
    os.makedirs(os.path.join(a.out, "raw"), exist_ok=True)
    path = os.path.join(a.out, "raw", re.sub(r"[^A-Za-z0-9._-]", "_", a.annotator) + ".jsonl")
    stamp = datetime.datetime.now().isoformat(timespec="seconds")
    # keep labels already imported for other prompts (e.g. a second 50-prompt file for the same annotator)
    keep = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            keep[r["prompt_id"]] = r
    for item, (lab, why) in sorted(got.items()):
        keep[item2pid[item]] = {"prompt_id": item2pid[item], "annotator": a.annotator, "labels": lab, "error": None,
                                "item": item, "why": why, "via": "chat paste", "imported_at": stamp,
                                "reply_file": os.path.basename(a.reply), "ids_repaired_in_reply": n_fixed}
    with open(path, "w", encoding="utf-8") as f:
        for r in keep.values():
            f.write(json.dumps(r) + "\n")
    shutil.copy(a.reply, os.path.join(a.out, "raw", re.sub(r"[^A-Za-z0-9._-]", "_", a.annotator) + "__" + os.path.basename(a.reply)))
    print(f"{len(keep)} prompts now in this annotator's file")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
