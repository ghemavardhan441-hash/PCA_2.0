"""Offline check of the v2 fixes on the 13 tasks PCA broke in the three runs (no API calls).

For each broken (track, task) it compares the old and the v2 evidence: file shown, whether it is a test file, whether the
snippet text exists verbatim in the harness snapshot, whether import lines are shown; and it runs the grounding check on the
old developer answers, to see which of the inventing answers v2 would have caught.
    python -I experiments/v2/offline_check.py --benchmark <CoderEval4Python.json>
"""
import argparse, csv, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [HERE]
from grounding import ungrounded, import_lines, repo_dir
import pandas as pd

TESTY = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|conftest\.py$")


def in_snapshot(project, rel, code):
    p = os.path.join(repo_dir(project), rel)
    return os.path.exists(p) and code.strip()[:200] in open(p, encoding="utf-8", errors="ignore").read()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--benchmark", required=True); a = ap.parse_args()
    ce = {r["_id"]: r for r in json.load(open(a.benchmark, encoding="utf-8"))["RECORDS"]}
    D = pd.read_csv(os.path.join(ROOT, "outputs", "stage6", "discordant_cases.csv"))
    br = D[D.kind == "reg"][["track", "id"]].drop_duplicates()
    old2 = json.load(open(os.path.join(ROOT, "outputs", "stage2", "stage2_resolved_snippets.json"), encoding="utf-8"))
    new2 = json.load(open(os.path.join(ROOT, "outputs", "v2", "stage2", "stage2_resolved_snippets.json"), encoding="utf-8"))
    A4 = json.load(open(os.path.join(ROOT, "outputs", "stage4", "answers.json"), encoding="utf-8"))
    ann = pd.read_excel(os.path.join(ROOT, "data", "annotations_LABELED.xlsx"))
    by = {(o["llm"], o["sample_id"]): k for k, o in old2.items()}
    lines, tot = [], dict(old_test=0, new_test=0, old_notsnap=0, new_notsnap=0, old_snips=0, new_snips=0, new_with_imports=0,
                          answers=0, answers_flagged=0)
    for _, r in br.iterrows():
        key = by.get((r.track, r.id))
        t = ce[r.id]; lines.append(f"\n## {r.track} / {t['name']} ({t['project']}, {t['file_path']})")
        if key is None:
            lines.append("  not in Stage 2 rows"); continue
        for lab, S in (("old", old2), ("v2", new2)):
            for typ, e in S[key]["A_res"].items():
                f = e["snippet_file"]; test = bool(TESTY.search(f)); snap = in_snapshot(t["project"], f, e["snippet_code"])
                imps = len(import_lines(t["project"], f)) if lab == "v2" else 0
                tot[f"{lab if lab == 'old' else 'new'}_snips"] += 1; tot[f"{lab if lab == 'old' else 'new'}_test"] += test
                tot[f"{lab if lab == 'old' else 'new'}_notsnap"] += not snap
                if lab == "v2":
                    tot["new_with_imports"] += imps > 0
                lines.append(f"  {lab:3s} {typ:5s} sim {e['max_similarity']:.2f}  {f}  test={test} in_snapshot={snap}" + (f" imports={imps}" if lab == "v2" else ""))
            if not S[key]["A_res"]:
                lines.append(f"  {lab:3s} (no repository evidence)")
        for qk, v in A4.items():
            if str(v["row"]) == key:
                seen = str(ann.loc[v["row"], "prompt"]) + " " + v["question"]
                b = ungrounded(v["dev_answer"], seen, t["project"], t["file_path"], t["name"])
                tot["answers"] += 1; tot["answers_flagged"] += bool(b)
                lines.append(f"  answer [{v['amb_type']}] flagged={b}  :: {v['dev_answer'][:160]!r}")
    out = os.path.join(ROOT, "outputs", "v2", "offline_check.md")
    open(out, "w", encoding="utf-8").write("# Offline check of v2 fixes on the broken tasks\n\n" + json.dumps(tot, indent=1) + "\n" + "\n".join(lines) + "\n")
    print(json.dumps(tot, indent=1)); print("written", out)


if __name__ == "__main__":
    main()
