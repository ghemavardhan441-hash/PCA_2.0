"""PCA v2: clarified prompt P' (Stage 5) and code generation (Stage 6) with the evidence and generation fixes.

Changes vs experiments/stage5_6/build_and_generate.py (everything else identical: templates' wording, T = 0.2, 800 tokens, n = 1):
  * evidence comes from the snapshot index (outputs/v2/stage2), each snippet cut on whole lines (<= 600 chars instead of a
    hard 400-character cut) and shown with its file's import lines;
  * answers are the grounded v2 answers (outputs/v2/stage4);
  * the generation template adds one rule: use only names that appear in the docstring or the repository context, and do
    not invent private attributes or helper functions.
The baseline prompt is unchanged, so the three existing baseline runs remain the comparison.

    python -I experiments/v2/build_and_generate_v2.py --benchmark <CoderEval4Python.json> [--runs 1,2,3] [--dry-run]
Writes outputs/v2/stage5/clarified_prompts.json and outputs/v2/stage6/harness/pcav2r<run>_<track>.jsonl
"""
import argparse, json, os, re, sys, threading, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [HERE, os.path.join(ROOT, "experiments"), os.path.join(ROOT, "experiments", "stage5_6"), os.path.join(ROOT, "PCA_1.0")]
from grounding import import_lines
from build_and_generate import clean, clar_block, K, NAMES, TRACK_MODELS, KEYS

V2 = os.path.join(ROOT, "outputs", "v2")
WORKERS = {"openai": 8, "gemini": 8, "sarvam": 2}
FULL_T = """Complete the following Python function. Output ONLY the complete function definition, no explanations, no markdown.

Function name: {name}

Docstring:
{doc}
{context}{clarifs}
Use the repository context and clarifications to understand what is intended. Only use functions, classes, modules and attributes that appear in the docstring or in the repository context above; do not invent private attributes or helper functions.

Write the complete function:"""


def trim_lines(code, limit=600):
    out, n = [], 0
    for ln in code.split("\n"):
        if n + len(ln) + 1 > limit and out:
            break
        out.append(ln); n += len(ln) + 1
    return "\n".join(out).rstrip()


def ctx_block(snips, project):
    snips = [(a, s) for a, s in snips if s.get("chunk", "").strip()]
    if not snips:
        return ""
    b = "\n# RELEVANT REPOSITORY CONTEXT:\n"
    for amb, s in snips:
        imps = import_lines(project, s["file"])
        b += f"# [{NAMES[K.index(amb)]}] from {s['file']}:\n"
        if imps:
            b += "#   # imports in this file:\n" + "".join(f"#   {ln}\n" for ln in imps)
        b += "".join(f"#   {ln}\n" for ln in trim_lines(s["chunk"]).split("\n"))
    return b


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--benchmark", required=True); ap.add_argument("--runs", default="1,2,3")
    ap.add_argument("--tracks", default="gpt,gemini,deepseek"); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--version", default="v2", choices=["v2", "v3", "v3sk"], help="v3 = v2 + target-file skeleton in answers and prompt")
    ap.add_argument("--repos", default="", help="comma-separated repositories to generate for (e.g. the dev split); default all")
    a = ap.parse_args()
    tag = {"v2": "pcav2", "v3": "pcav3", "v3sk": "pcav3sk"}[a.version]; VD = os.path.join(ROOT, "outputs", "v3" if a.version == "v3sk" else a.version)
    if a.version in ("v3", "v3sk"):
        sys.path.insert(0, os.path.join(ROOT, "experiments", "v3")); from skeleton import build_skeleton, skeleton_block
    keep_repos = set(x for x in a.repos.split(",") if x)
    runs = [int(x) for x in a.runs.split(",")]; tracks = a.tracks.split(",")
    o5, o6 = os.path.join(VD, "stage5"), os.path.join(VD, "stage6"); hz = os.path.join(o6, "harness")
    for d in (o5, o6, hz):
        os.makedirs(d, exist_ok=True)
    ce = {r["_id"]: r for r in json.load(open(a.benchmark, encoding="utf-8"))["RECORDS"]}
    S2 = json.load(open(os.path.join(V2, "stage2", "stage2_resolved_snippets.json"), encoding="utf-8"))
    A4 = json.load(open(os.path.join(VD, "stage4", "answers.json"), encoding="utf-8"))
    plan = json.load(open(os.path.join(V2, "stage3", "stage3_plan.json"), encoding="utf-8"))
    qa = defaultdict(list)
    for v in A4.values():
        qa[str(v["row"])].append(v)
    P = {}
    for key, o in S2.items():
        llm, sid = o["llm"], o["sample_id"]; rec = ce[sid]
        snips = [(t, {"file": e["snippet_file"], "chunk": e["snippet_code"]}) for t, e in o["A_res"].items()]
        order = {t: i for i, t in enumerate(plan[key]["ask"])}
        qs = sorted(qa.get(key, []), key=lambda v: order.get(v["amb_type"], 9))
        dev = [dict(amb_type=v["amb_type"], question=v["question"], answer=v["dev_answer"]) for v in qs if not str(v["dev_answer"]).startswith("[err")]
        cb, qb = ctx_block(snips, rec["project"]), clar_block(dev)
        if a.version == "v3sk":  # control: file context only (no snippets, no clarifications)
            cb, qb = skeleton_block(build_skeleton(rec["project"], rec["file_path"], rec["name"], rec["code"]), rec["file_path"]), ""
        elif a.version == "v3":
            cb = skeleton_block(build_skeleton(rec["project"], rec["file_path"], rec["name"], rec["code"]), rec["file_path"]) + cb
        P[f"{llm}::{sid}"] = dict(llm=llm, sample_id=sid, row=int(key), name=rec["name"], level=rec["level"], docstring=rec["docstring"],
                                  context_block=cb, clarif_block=qb, n_detected=len(o["priority_order"]), n_repo_supported=len(snips), n_qa=len(dev))
    json.dump(P, open(os.path.join(o5, f"clarified_prompts_{a.version}.json" if a.version == "v3sk" else "clarified_prompts.json"), "w", encoding="utf-8"), indent=1)
    print(f"Stage 5 v2: {len(P)} prompts; with context {sum(bool(p['context_block']) for p in P.values())}, "
          f"with clarifications {sum(bool(p['clarif_block']) for p in P.values())}, unchanged {sum(not p['context_block'] and not p['clarif_block'] for p in P.values())}")
    if a.dry_run:
        return
    from api_keys import load_keys
    load_keys(tuple(KEYS[TRACK_MODELS[t].split(':')[0]] for t in tracks)); os.environ.setdefault("PCA_LOG_DIR", o6)
    from llm_client import chat, LLMError

    def text_for(p):
        return FULL_T.format(name=p["name"], doc=p["docstring"][:2000], context=p["context_block"][:5000 if a.version != "v2" else 3000], clarifs=p["clarif_block"][:2500])

    ck = os.path.join(o6, f"codegen_{a.version}.json"); G = json.load(open(ck, encoding="utf-8")) if os.path.exists(ck) else {}
    lock = threading.Lock()
    jobs = defaultdict(list)
    for pk, p in P.items():
        if p["llm"] not in tracks or (keep_repos and ce[p["sample_id"]]["project"] not in keep_repos):
            continue
        for r in runs:
            gk = f"{pk}::{tag}::r{r}"
            if gk in G and "pass  # err" not in G[gk]["code"]:
                continue
            jobs[TRACK_MODELS[p["llm"]].split(":")[0]].append((gk, p, r, TRACK_MODELS[p["llm"]]))
    print({k: len(v) for k, v in jobs.items()}, "generations to run", flush=True)

    def work(job):
        gk, p, r, model = job
        try:
            txt = chat(text_for(p), spec=model, temperature=0.2, max_tokens=800, retries=6, stage=f"{a.version}_stage6",
                       meta={"task_id": p["sample_id"], "track": p["llm"], "condition": tag, "rep": r})
            code = clean(txt, p["name"])
        except LLMError as e:
            code = f"def {p['name']}():\n    pass  # err {e}"
        return gk, dict(llm=p["llm"], sample_id=p["sample_id"], condition=tag, run=r, model=model, code=code)

    t0 = time.time(); done = [0]

    def run_provider(prov):
        with ThreadPoolExecutor(WORKERS[prov]) as ex:
            for fut in as_completed([ex.submit(work, j) for j in jobs[prov]]):
                gk, res = fut.result()
                with lock:
                    G[gk] = res; done[0] += 1
                    if done[0] % 50 == 0:
                        json.dump(G, open(ck, "w", encoding="utf-8"), indent=1); print(f"  {done[0]} done ({time.time() - t0:.0f}s)", flush=True)

    with ThreadPoolExecutor(len(jobs) or 1) as ex:
        list(ex.map(run_provider, list(jobs)))
    json.dump(G, open(ck, "w", encoding="utf-8"), indent=1)
    for t in tracks:
        for r in runs:
            with open(os.path.join(hz, f"{tag}r{r}_{t}.jsonl"), "w", encoding="utf-8", newline="\n") as f:
                for v in G.values():
                    if v["llm"] == t and v["run"] == r:
                        f.write(json.dumps({"_id": v["sample_id"], "generate_results": [v["code"]]}) + "\n")
    print(f"done: {len(G)} generations, {sum('pass  # err' in v['code'] for v in G.values())} failed")


if __name__ == "__main__":
    main()
