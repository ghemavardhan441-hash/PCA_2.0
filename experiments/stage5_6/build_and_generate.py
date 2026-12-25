"""Stage 5 (clarified prompt P') + Stage 6 phase A (code generation) on the leak-free pipeline outputs.

P' = docstring (+) repository context block from Stage 2 (+) clarification block from Stage 4 — same blocks and generation
templates as the submitted pipeline (stage5_prompt_construction.py, stage6_evaluation.py), T = 0.2, 800 tokens, n = 1.
Conditions per (generator track, task):
  baseline   docstring only
  pca        context + developer-simulated Q&A          (primary, leakage-free)
  ctx_only   context only                                (ablation: no clarification)
  qa_only    developer-simulated Q&A only                (ablation: no repository context)
  oracle     context + oracle Q&A (reference-informed)   (upper bound only)
Every condition of a track uses the same model in the same run, so comparisons are paired.

    python -I experiments/stage5_6/build_and_generate.py --benchmark <CoderEval4Python.json> [--workers 8] [--dry-run]
Writes outputs/stage5/clarified_prompts.json and outputs/stage6/harness/<condition>_<track>.jsonl for PythonExec.py.
"""
import argparse, json, os, re, sys, threading, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "experiments"), os.path.join(ROOT, "PCA_1.0")]
K = ["func", "param", "dep", "ctx"]; NAMES = ["Functional", "Parametric", "Dependency", "Contextual"]
TRACK_MODELS = {"gpt": "openai:gpt-4.1-mini", "gemini": "gemini:gemini-2.5-flash", "deepseek": "sarvam:deepseekv4.1-flash-1214"}
KEYS = {"openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY", "sarvam": "SARVAM_API_KEY"}
CONDS = ["baseline", "pca", "ctx_only", "qa_only", "oracle"]

BASE_T = """Complete the following Python function based on its docstring. Output ONLY the complete function definition, no explanations, no markdown.

Function name: {name}

Docstring:
{doc}

Write the complete function:"""
FULL_T = """Complete the following Python function. Output ONLY the complete function definition, no explanations, no markdown.

Function name: {name}

Docstring:
{doc}
{context}{clarifs}
Write the complete function:"""


def ctx_block(snips):
    snips = [(a, s) for a, s in snips if s.get("chunk", "").strip()]
    if not snips:
        return ""
    b = "\n# RELEVANT REPOSITORY CONTEXT:\n"
    for amb, s in snips:
        b += f"# [{NAMES[K.index(amb)]}] from {s['file']}:\n" + "".join(f"#   {ln}\n" for ln in s["chunk"][:400].split("\n"))
    return b


def clar_block(qas):
    if not qas:
        return ""
    return "\n# CLARIFICATIONS:\n" + "".join(f"# [{NAMES[K.index(c['amb_type'])]}] Q: {c['question']}\n#   A: {c['answer']}\n" for c in qas)


def clean(t, fn):
    if not t:
        return f"def {fn}():\n    pass"
    t = re.sub(r"```python\n?", "", t); t = re.sub(r"```\n?", "", t).strip()
    if not t.lstrip().startswith("def "):
        mm = re.search(r"(def .*)", t, re.DOTALL)
        if mm:
            t = mm.group(1)
    return t.strip()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--benchmark", required=True); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--tracks", default="gpt,gemini,deepseek")
    a = ap.parse_args()
    tracks = a.tracks.split(",")
    o5 = os.path.join(ROOT, "outputs", "stage5"); o6 = os.path.join(ROOT, "outputs", "stage6"); hz = os.path.join(o6, "harness")
    for d in (o5, o6, hz):
        os.makedirs(d, exist_ok=True)
    ann = pd.read_excel(os.path.join(ROOT, "data", "annotations_LABELED.xlsx"))
    ce = {r["_id"]: r for r in json.load(open(a.benchmark, encoding="utf-8"))["RECORDS"]}
    S2 = json.load(open(os.path.join(ROOT, "outputs", "stage2", "stage2_resolved_snippets.json"), encoding="utf-8"))
    A4 = json.load(open(os.path.join(ROOT, "outputs", "stage4", "answers.json"), encoding="utf-8"))
    plan = json.load(open(os.path.join(ROOT, "outputs", "stage3", "stage3_plan.json"), encoding="utf-8"))
    qa = defaultdict(list)
    for v in A4.values():
        qa[str(v["row"])].append(v)

    P = {}
    for key, o in S2.items():
        llm = o["llm"]; sid = o["sample_id"]; rec = ce[sid]
        snips = [(t, {"file": e["snippet_file"], "chunk": e["snippet_code"]}) for t, e in o["A_res"].items()]
        order = {t: i for i, t in enumerate(plan[key]["ask"])}
        qs = sorted(qa.get(key, []), key=lambda v: order.get(v["amb_type"], 9))
        dev = [dict(amb_type=v["amb_type"], question=v["question"], answer=v["dev_answer"]) for v in qs if not str(v["dev_answer"]).startswith("[err")]
        ora = [dict(amb_type=v["amb_type"], question=v["question"], answer=v["oracle_answer"]) for v in qs if not str(v["oracle_answer"]).startswith("[err")]
        cb, qb, ob = ctx_block(snips), clar_block(dev), clar_block(ora)
        P[f"{llm}::{sid}"] = dict(llm=llm, sample_id=sid, row=int(key), name=rec["name"], level=rec["level"], docstring=rec["docstring"],
                                  context_block=cb, clarif_block=qb, oracle_block=ob, n_detected=len(o["priority_order"]),
                                  n_repo_supported=len(snips), n_qa=len(dev))
    json.dump(P, open(os.path.join(o5, "clarified_prompts.json"), "w", encoding="utf-8"), indent=1)
    by = defaultdict(int)
    for p in P.values():
        by[p["llm"]] += 1
    print(f"Stage 5: {len(P)} (track, task) prompts {dict(by)}; with context {sum(bool(p['context_block']) for p in P.values())}, "
          f"with clarifications {sum(bool(p['clarif_block']) for p in P.values())}, unchanged {sum(not p['context_block'] and not p['clarif_block'] for p in P.values())}")
    if a.dry_run:
        return

    from api_keys import load_keys
    load_keys(tuple(KEYS[TRACK_MODELS[t].split(':')[0]] for t in tracks)); os.environ.setdefault("PCA_LOG_DIR", o6)
    from llm_client import chat, LLMError

    def text_for(p, c):
        doc = p["docstring"][:2000]
        if c == "baseline":
            return BASE_T.format(name=p["name"], doc=doc)
        ctx = p["context_block"][:2500] if c in ("pca", "ctx_only", "oracle") else ""
        cl = (p["oracle_block"] if c == "oracle" else p["clarif_block"])[:2500] if c in ("pca", "qa_only", "oracle") else ""
        return FULL_T.format(name=p["name"], doc=doc, context=ctx, clarifs=cl)

    ck = os.path.join(o6, "codegen.json"); G = json.load(open(ck, encoding="utf-8")) if os.path.exists(ck) else {}
    lock = threading.Lock()
    jobs = []
    for pk, p in P.items():
        if p["llm"] not in tracks:
            continue
        for c in CONDS:
            gk = f"{pk}::{c}"; model = TRACK_MODELS[p["llm"]]
            if gk in G and G[gk]["model"] == model and not G[gk]["code"].lstrip().startswith(f"def {p['name']}():\n    pass  # err"):
                continue
            jobs.append((gk, p, c, model))
    print(f"{len(jobs)} generations to run with {a.workers} workers")

    def work(job):
        gk, p, c, model = job
        try:
            txt = chat(text_for(p, c), spec=model, temperature=0.2, max_tokens=800, retries=4, stage="stage6",
                       meta={"task_id": p["sample_id"], "track": p["llm"], "condition": c})
            code = clean(txt, p["name"])
        except LLMError as e:
            code = f"def {p['name']}():\n    pass  # err {e}"
        return gk, dict(llm=p["llm"], sample_id=p["sample_id"], condition=c, model=model, code=code)

    t0 = time.time(); done = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for fut in as_completed([ex.submit(work, j) for j in jobs]):
            gk, r = fut.result()
            with lock:
                G[gk] = r; done += 1
                if done % 50 == 0:
                    json.dump(G, open(ck, "w", encoding="utf-8"), indent=1); print(f"  {done}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    json.dump(G, open(ck, "w", encoding="utf-8"), indent=1)
    errs = sum("pass  # err" in v["code"] for v in G.values())
    for t in tracks:
        for c in CONDS:
            with open(os.path.join(hz, f"{c}_{t}.jsonl"), "w", encoding="utf-8", newline="\n") as f:
                for v in G.values():
                    if v["llm"] == t and v["condition"] == c:
                        f.write(json.dumps({"_id": v["sample_id"], "generate_results": [v["code"]]}) + "\n")
    json.dump({"tracks": {t: TRACK_MODELS[t] for t in tracks}, "temperature": 0.2, "max_tokens": 800, "n": 1},
              open(os.path.join(o6, "models_used.json"), "w"), indent=1)
    print(f"done: {len(G)} generations, {errs} failed; harness files in {hz}")


if __name__ == "__main__":
    main()
