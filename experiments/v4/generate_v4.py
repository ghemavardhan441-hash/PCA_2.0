"""PCA v4 candidates (all within PCA's scope: same masked repository evidence, same questions, same generators).

Built on the submitted design (outputs/stage2, stage3). Two independent changes, testable alone or together:
  --answers strong   developer answers from a stronger simulated developer (gpt-4.1 instead of gpt-4.1-mini), same prompt,
                     same masked top-3 evidence (made with experiments/stage4/stage4_answers.py and PCA_ROLE_ANSWERER).
  --refine           Stage 5 turns the Q&A into a short list of concrete requirements (ClarifyGPT-style requirement refinement):
                     only what the developer's answers actually state, answers that add nothing are dropped. The generator sees
                     the docstring + repository context + these requirements instead of the raw Q&A transcript.
Generation settings are unchanged (template wording, T = 0.2, 800 tokens, n = 1).

    python -I experiments/v4/generate_v4.py --benchmark <json> --variant A|R|AR --runs 1,2 [--repos <comma list>]
Variant tags: pcav4a (strong answers), pcav4r (refine), pcav4ar (both). Writes outputs/v4/stage6/harness/<tag>r<run>_<track>.jsonl
"""
import argparse, json, os, re, sys, threading, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "experiments"), os.path.join(ROOT, "experiments", "stage5_6"), os.path.join(ROOT, "PCA_1.0")]
from build_and_generate import FULL_T, ctx_block, clar_block, clean, K, NAMES, TRACK_MODELS, KEYS

V4 = os.path.join(ROOT, "outputs", "v4"); WORKERS = {"openai": 8, "gemini": 8, "sarvam": 2}
REFINE_T = """You are preparing a clarified requirement for a code generator. Below are a Python function's docstring and a clarification dialogue with the developer who wrote it.

FUNCTION: {name}

DOCSTRING:
{doc}

CLARIFICATION DIALOGUE:
{qa}

Rewrite the developer's answers as a short list of concrete requirements for the implementation.
Rules:
- At most 5 bullets, one sentence each, starting with "- ".
- Keep only what the developer's answers actually state. Do not add your own assumptions.
- Drop answers that say the detail is not specified or unknown, and answers that only repeat the docstring.
- Do not write code.
If nothing useful remains, output exactly: NONE"""


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--benchmark", required=True); ap.add_argument("--variant", required=True, choices=["A", "R", "AR"])
    ap.add_argument("--runs", default="1,2"); ap.add_argument("--repos", default=""); ap.add_argument("--tracks", default="gpt,gemini,deepseek")
    a = ap.parse_args(); runs = [int(x) for x in a.runs.split(",")]; tracks = a.tracks.split(","); keep = set(x for x in a.repos.split(",") if x)
    tag = {"A": "pcav4a", "R": "pcav4r", "AR": "pcav4ar"}[a.variant]
    strong = "A" in a.variant; refine = "R" in a.variant
    o5, o6 = os.path.join(V4, "stage5"), os.path.join(V4, "stage6"); hz = os.path.join(o6, "harness")
    for d in (o5, o6, hz):
        os.makedirs(d, exist_ok=True)
    ce = {r["_id"]: r for r in json.load(open(a.benchmark, encoding="utf-8"))["RECORDS"]}
    S2 = json.load(open(os.path.join(ROOT, "outputs", "stage2", "stage2_resolved_snippets.json"), encoding="utf-8"))
    plan = json.load(open(os.path.join(ROOT, "outputs", "stage3", "stage3_plan.json"), encoding="utf-8"))
    A4 = json.load(open(os.path.join(V4, "stage4_strong", "answers.json") if strong else os.path.join(ROOT, "outputs", "stage4", "answers.json"), encoding="utf-8"))
    qa = defaultdict(list)
    for v in A4.values():
        qa[str(v["row"])].append(v)
    from api_keys import load_keys
    load_keys(tuple(sorted({KEYS[TRACK_MODELS[t].split(":")[0]] for t in tracks} | {"OPENAI_API_KEY"}))); os.environ.setdefault("PCA_LOG_DIR", o6)
    from llm_client import chat, LLMError

    # Stage 5: prompts (refinement cached per row: it depends only on the docstring and the Q&A)
    rf_path = os.path.join(o5, f"refined_{'strong' if strong else 'base'}.json")
    RF = json.load(open(rf_path, encoding="utf-8")) if os.path.exists(rf_path) else {}
    P, need = {}, []
    for key, o in S2.items():
        rec = ce[o["sample_id"]]
        if o["llm"] not in tracks or (keep and rec["project"] not in keep):
            continue
        snips = [(t, {"file": e["snippet_file"], "chunk": e["snippet_code"]}) for t, e in o["A_res"].items()]
        order = {t: i for i, t in enumerate(plan[key]["ask"])}
        qs = sorted(qa.get(key, []), key=lambda v: order.get(v["amb_type"], 9))
        dev = [dict(amb_type=v["amb_type"], question=v["question"], answer=v["dev_answer"]) for v in qs if not str(v["dev_answer"]).startswith("[err")]
        P[f"{o['llm']}::{o['sample_id']}"] = dict(llm=o["llm"], sample_id=o["sample_id"], row=key, name=rec["name"], docstring=rec["docstring"],
                                                  context_block=ctx_block(snips), qas=dev)
        if refine and dev and key not in RF:
            need.append((key, rec, dev))
    if need:
        print(f"refining {len(need)} Q&A sets", flush=True)

        def rf(job):
            key, rec, dev = job
            txt = "\n".join(f"[{NAMES[K.index(c['amb_type'])]}] Q: {c['question']}\nA: {c['answer']}" for c in dev)
            try:
                return key, chat(REFINE_T.format(name=rec["name"], doc=rec["docstring"][:2000], qa=txt), role="question_generator",
                                 temperature=0.0, max_tokens=300, retries=4, stage="v4_refine").strip()
            except LLMError as e:
                return key, f"[err {e}]"
        with ThreadPoolExecutor(8) as ex:
            for key, r in ex.map(rf, need):
                RF[key] = r
        json.dump(RF, open(rf_path, "w", encoding="utf-8"), indent=1)
    for p in P.values():
        if refine:
            r = RF.get(p["row"], "NONE") if p["qas"] else "NONE"
            bullets = [l.strip() for l in r.split("\n") if l.strip().startswith("- ")] if not r.startswith(("NONE", "[err")) else []
            p["clarif_block"] = ("\n# CLARIFIED REQUIREMENTS (from the developer):\n" + "".join(f"# {b}\n" for b in bullets[:5])) if bullets else ""
        else:
            p["clarif_block"] = clar_block(p["qas"])
    json.dump(P, open(os.path.join(o5, f"prompts_{tag}.json"), "w", encoding="utf-8"), indent=1)
    print(f"{tag}: {len(P)} prompts; with clarifications {sum(bool(p['clarif_block']) for p in P.values())}; "
          f"with context {sum(bool(p['context_block']) for p in P.values())}", flush=True)

    ck = os.path.join(o6, f"codegen_{tag}.json"); G = json.load(open(ck, encoding="utf-8")) if os.path.exists(ck) else {}
    jobs = defaultdict(list)
    for pk, p in P.items():
        for r in runs:
            gk = f"{pk}::{tag}::r{r}"
            if gk not in G or "pass  # err" in G[gk]["code"]:
                jobs[TRACK_MODELS[p["llm"]].split(":")[0]].append((gk, p, r, TRACK_MODELS[p["llm"]]))
    print({k: len(v) for k, v in jobs.items()}, "generations", flush=True); lock = threading.Lock()

    def work(job):
        gk, p, r, model = job
        txt = FULL_T.format(name=p["name"], doc=p["docstring"][:2000], context=p["context_block"][:2500], clarifs=p["clarif_block"][:2500])
        try:
            code = clean(chat(txt, spec=model, temperature=0.2, max_tokens=800, retries=6, stage="v4_stage6",
                              meta={"task_id": p["sample_id"], "track": p["llm"], "condition": tag, "rep": r}), p["name"])
        except LLMError as e:
            code = f"def {p['name']}():\n    pass  # err {e}"
        return gk, dict(llm=p["llm"], sample_id=p["sample_id"], condition=tag, run=r, model=model, code=code)

    def run_provider(prov):
        with ThreadPoolExecutor(WORKERS[prov]) as ex:
            for fut in as_completed([ex.submit(work, j) for j in jobs[prov]]):
                gk, res = fut.result()
                with lock:
                    G[gk] = res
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
