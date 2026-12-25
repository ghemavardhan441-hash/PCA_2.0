"""Ablation: PCA without the Stage 1 detector (every ambiguity type treated as present for every requirement).

Everything downstream is unchanged: Stage 2 masked retrieval for all four types (theta = 0.45); no cascade (it needs detector
scores); the unresolved types are asked up to the same budget k = 3, in a fixed order by training-label prevalence
(Contextual, Functional, Dependency, Parametric); questions/answers with the same generator, answerer and templates (reused
when the same (requirement, type) was already asked in the main run, which gives identical inputs); code generation and
evaluation exactly as the main run.

    python -I experiments/stage5_6/ablation_no_detector.py --index <dir> --benchmark <CoderEval4Python.json>
Writes outputs/ablation_no_detector/ and outputs/stage6/harness/nodet_<track>.jsonl.
"""
import argparse, json, os, pickle, re, sys, time, threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "experiments"), os.path.join(ROOT, "experiments", "stage2"), os.path.join(ROOT, "PCA_1.0"), HERE]
from api_keys import load_keys
from stage2_resolve import Encoder, mask_for, TEMPLATES, THETA
import build_and_generate as BG

K = ["func", "param", "dep", "ctx"]; ORDER = ["ctx", "func", "dep", "param"]; BUDGET = 3; TOPK = 3


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--index", required=True); ap.add_argument("--benchmark", required=True)
    ap.add_argument("--workers", type=int, default=8); a = ap.parse_args()
    out = os.path.join(ROOT, "outputs", "ablation_no_detector"); os.makedirs(out, exist_ok=True)
    os.environ["PCA_RUN_LOG"] = os.path.join(out, "llm_calls.jsonl")
    load_keys(("OPENAI_API_KEY", "GEMINI_API_KEY", "SARVAM_API_KEY"))
    from llm_client import chat, LLMError
    ann = pd.read_excel(os.path.join(ROOT, "data", "annotations_LABELED.xlsx"))
    ce = {r["_id"]: r for r in json.load(open(a.benchmark, encoding="utf-8"))["RECORDS"]}
    S2 = json.load(open(os.path.join(ROOT, "outputs", "stage2", "stage2_resolved_snippets.json"), encoding="utf-8"))
    Q0 = json.load(open(os.path.join(ROOT, "outputs", "stage3", "questions.json"), encoding="utf-8"))
    A0 = json.load(open(os.path.join(ROOT, "outputs", "stage4", "answers.json"), encoding="utf-8"))
    C = pickle.load(open(os.path.join(a.index, "repo_chunks.pkl"), "rb")); EM = pickle.load(open(os.path.join(a.index, "repo_embeddings.pkl"), "rb"))
    enc = Encoder(); t0 = time.time()

    # Stage 2 for all four types
    keys = list(S2); texts = []
    for key in keys:
        pr = str(ann.loc[int(key), "prompt"])[:1500]
        texts += [f"{pr} {TEMPLATES[k]}" for k in K]
    QE = enc(texts); masks = {}; plan = {}
    for n, key in enumerate(keys):
        o = S2[key]; sid = o["sample_id"]; task = ce[sid]; repo = task["project"]; res, unres = {}, []
        for j, k in enumerate(K):
            if repo not in C:
                unres.append(k); continue
            if sid not in masks:
                masks[sid] = mask_for(task, C[repo])
            sims = np.where(masks[sid], -np.inf, EM[repo] @ QE[4 * n + j]); b = int(np.argmax(sims))
            if sims[b] >= THETA:
                res[k] = {"file": C[repo][b]["file"], "chunk": C[repo][b]["chunk"], "sim": float(sims[b])}
            else:
                unres.append(k)
        ask = [k for k in ORDER if k in unres][:BUDGET]
        plan[key] = dict(llm=o["llm"], sample_id=sid, resolved=res, unresolved=unres, ask=ask)
    print(f"retrieval for all types done ({time.time() - t0:.0f}s): supported {sum(len(p['resolved']) for p in plan.values())}, "
          f"asked {sum(len(p['ask']) for p in plan.values())}", flush=True)

    # Stage 3 + 4 (reuse identical (requirement, type) items from the main run)
    src3 = open(os.path.join(ROOT, "PCA_1.0", "stage3_question_generation.py"), encoding="utf-8").read()
    ns = {"chat": chat, "LLMError": LLMError}; exec(src3[src3.index("QUESTION_TEMPLATES = {"):src3.index("# PART 4: GENERATE QUESTIONS")], ns)
    src4 = open(os.path.join(ROOT, "PCA_1.0", "stage4_answer_elicitation.py"), encoding="utf-8").read()
    ns4 = {}; exec(src4[src4.index('DEV_T = """'):src4.index("def ask(")], ns4)
    ck = os.path.join(out, "qa.json"); QA = json.load(open(ck, encoding="utf-8")) if os.path.exists(ck) else {}
    todo = []
    for key, p in plan.items():
        for k in p["ask"]:
            qk = f"{key}_{k}"
            if qk in QA:
                continue
            if qk in A0:
                QA[qk] = dict(amb_type=k, question=A0[qk]["question"], answer=A0[qk]["dev_answer"], source="reused")
            else:
                todo.append((key, k))
    print(f"questions+answers: reused {sum(v['source'] == 'reused' for v in QA.values())}, to generate {len(todo)}", flush=True)
    prep = []
    if todo:
        qtexts = []
        qs = {}
        for key, k in todo:
            qs[(key, k)] = None
        # generate questions first (parallel), then retrieve developer context, then answer (parallel)
        def gq(item):
            key, k = item
            return item, ns["generate_question"](str(ann.loc[int(key), "prompt"]), k)
        with ThreadPoolExecutor(a.workers) as ex:
            for item, q in ex.map(gq, todo):
                qs[item] = q
        QE2 = enc([f"{str(ann.loc[int(key), 'prompt'])[:800]} {qs[(key, k)]}" for key, k in todo])
        for i, (key, k) in enumerate(todo):
            sid = plan[key]["sample_id"]; task = ce[sid]; repo = task["project"]; ctx = []
            if repo in C:
                sims = np.where(masks[sid], -np.inf, EM[repo] @ QE2[i])
                ctx = [{"file": C[repo][j]["file"], "code": C[repo][j]["chunk"][:500]} for j in np.argsort(sims)[-TOPK:][::-1]]
            prep.append((key, k, qs[(key, k)], ctx))

        def ans(item):
            key, k, q, ctx = item
            ctx_txt = "\n\n".join(f"# {c['file']}\n{c['code']}" for c in ctx) or "(none)"
            try:
                r = chat(ns4["DEV_T"].format(prompt=str(ann.loc[int(key), "prompt"])[:2000], question=q, ctx=ctx_txt[:3000]),
                         role="answerer", temperature=0.3, max_tokens=300, retries=3, stage="ablation_dev_answer").strip()
            except LLMError as e:
                r = f"[err {e}]"
            return f"{key}_{k}", dict(amb_type=k, question=q, answer=r, source="generated")
        with ThreadPoolExecutor(a.workers) as ex:
            for qk, v in ex.map(ans, prep):
                QA[qk] = v
        json.dump(QA, open(ck, "w", encoding="utf-8"), indent=1)
    json.dump(plan, open(os.path.join(out, "plan.json"), "w", encoding="utf-8"), indent=1)
    json.dump(QA, open(ck, "w", encoding="utf-8"), indent=1)

    # Stage 5 + 6
    gk_path = os.path.join(out, "codegen.json"); G = json.load(open(gk_path, encoding="utf-8")) if os.path.exists(gk_path) else {}
    jobs = []
    for key, p in plan.items():
        rec = ce[p["sample_id"]]; gk = f"{p['llm']}::{p['sample_id']}"
        if gk in G and "pass  # err" not in G[gk]["code"]:
            continue
        cb = BG.ctx_block([(k, {"file": v["file"], "chunk": v["chunk"]}) for k, v in p["resolved"].items()])
        qas = [QA[f"{key}_{k}"] for k in p["ask"] if not str(QA[f"{key}_{k}"]["answer"]).startswith("[err")]
        qb = BG.clar_block([dict(amb_type=v["amb_type"], question=v["question"], answer=v["answer"]) for v in qas])
        txt = BG.FULL_T.format(name=rec["name"], doc=rec["docstring"][:2000], context=cb[:2500], clarifs=qb[:2500])
        jobs.append((gk, p, rec, txt))
    jobs = list({j[0]: j for j in jobs}.values())
    print(f"code generation: {len(jobs)}", flush=True)
    lock = threading.Lock()

    def gen(job):
        gk, p, rec, txt = job; model = BG.TRACK_MODELS[p["llm"]]
        try:
            code = BG.clean(chat(txt, spec=model, temperature=0.2, max_tokens=800, retries=5, stage="ablation_stage6"), rec["name"])
        except LLMError as e:
            code = f"def {rec['name']}():\n    pass  # err {e}"
        return gk, dict(llm=p["llm"], sample_id=p["sample_id"], model=model, code=code)
    for track, w in (("gpt", a.workers), ("gemini", a.workers), ("deepseek", 2)):
        with ThreadPoolExecutor(w) as ex:
            for gk, r in ex.map(gen, [j for j in jobs if j[1]["llm"] == track]):
                with lock:
                    G[gk] = r
        json.dump(G, open(gk_path, "w", encoding="utf-8"), indent=1)
    hz = os.path.join(ROOT, "outputs", "stage6", "harness")
    for t in BG.TRACK_MODELS:
        with open(os.path.join(hz, f"nodet_{t}.jsonl"), "w", encoding="utf-8", newline="\n") as f:
            for v in G.values():
                if v["llm"] == t:
                    f.write(json.dumps({"_id": v["sample_id"], "generate_results": [v["code"]]}) + "\n")
    print(f"done ({time.time() - t0:.0f}s): {len(G)} generations, {sum('pass  # err' in v['code'] for v in G.values())} failed", flush=True)


if __name__ == "__main__":
    main()
