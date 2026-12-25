"""Informed simulated developer (fix for the answering stage, see verified_runs/ROOT_CAUSE_E1.md section 6).

The submitted Stage 4 "developer" saw only the requirement, the question and three repository chunks, so it could not add
anything the repository did not already show. Following ClarifyGPT's protocol (its simulated user sees the requirement and
the ground-truth tests), this developer knows the intent:
  * the requirement (docstring) and CoderEval's human-written description (human_label);
  * CoderEval's oracle_context: the NAMES of the project functions, classes and variables the intended implementation uses.
It never sees the reference code or the tests, must answer in prose without code, and may say a point is not settled.

The SAME developer answers PCA's questions (GPT track, Stage 3) and ClarifyGPT's questions, so the two clarification methods
share one answer source (TA plan, E1).

    python -I experiments/e1/informed_dev.py --benchmark path/to/CoderEval4Python.json [--dry-run]
Writes outputs/e1/informed_dev.json: {sample_id: {pca_block, cg_block, pca_qa, cg_qa}}.
"""
import argparse, ast, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "experiments"), os.path.join(ROOT, "PCA_1.0")]
OUT = os.path.join(ROOT, "outputs", "e1")
K = ["func", "param", "dep", "ctx"]; NAMES = ["Functional", "Parametric", "Dependency", "Contextual"]
SPEC = "openai:gpt-4.1-mini"

INF_T = """You are the developer who asked for the function below. Before implementing it, a colleague asks you a clarifying question. You know what you want: your request, your own description of it, and the project names your implementation should use.

YOUR REQUEST (docstring of `{name}`):
{doc}

WHAT YOU WANT, IN YOUR OWN WORDS:
{label}

PROJECT NAMES YOUR IMPLEMENTATION SHOULD USE:
- functions / methods: {apis}
- classes / modules: {classes}
- variables / constants: {vars}

QUESTION:
{question}

Answer as the developer in 1-3 plain sentences. Rules:
- Do not write code, code blocks, statements or the function body.
- You may mention any of the project names above when they are relevant to the question.
- If your request does not settle the point, say so briefly and state the simplest reasonable choice.
ANSWER:"""


def names(oc):
    try:
        d = json.loads(oc)
    except Exception:
        return {}, False
    out = {}
    for k in ("apis", "classes", "vars"):
        v = d.get(k, "[]")
        try:
            v = ast.literal_eval(v) if isinstance(v, str) else v
        except Exception:
            v = []
        out[k] = ", ".join(dict.fromkeys(str(x) for x in v)) or "(none)"
    return out, True


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--benchmark", required=True); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--track", default="gpt", help="gpt (PCA + ClarifyGPT questions) or deepseek / gemini (PCA questions only)")
    a = ap.parse_args(); T = a.track
    ce = {r["_id"]: r for r in json.load(open(a.benchmark, encoding="utf-8"))["RECORDS"]}
    P = {p["sample_id"]: p for p in json.load(open(os.path.join(ROOT, "outputs", "stage5", "clarified_prompts.json"), encoding="utf-8")).values() if p["llm"] == T}
    A4 = json.load(open(os.path.join(ROOT, "outputs", "stage4", "answers.json"), encoding="utf-8"))
    plan = json.load(open(os.path.join(ROOT, "outputs", "stage3", "stage3_plan.json"), encoding="utf-8"))
    CG = json.load(open(os.path.join(OUT, "clarifygpt.json"), encoding="utf-8"))
    jobs = []  # (sid, method, amb_type, order, question)
    for v in A4.values():
        key = str(v["row"])
        if plan[key]["llm"] == T and v["sample_id"] in P:
            jobs.append((v["sample_id"], "pca", v["amb_type"], plan[key]["ask"].index(v["amb_type"]), v["question"]))
    for sid, c in (CG.items() if T == "gpt" else []):
        qs = ast.literal_eval(c["questions"]) if isinstance(c["questions"], str) else (c["questions"] or [])
        for i, q in enumerate(qs):
            jobs.append((sid, "cg", None, i, q))
    print(f"questions: PCA {sum(j[1] == 'pca' for j in jobs)} on {len({j[0] for j in jobs if j[1] == 'pca'})} tasks, "
          f"ClarifyGPT {sum(j[1] == 'cg' for j in jobs)} on {len({j[0] for j in jobs if j[1] == 'cg'})} tasks")

    def msg(sid, q):
        r = ce[sid]; nm, _ = names(r["oracle_context"])
        return INF_T.format(name=r["name"], doc=r["docstring"][:1500], label=(r["human_label"] or "").strip()[:800] or "(same as the request)",
                            apis=nm.get("apis", "(none)"), classes=nm.get("classes", "(none)"), vars=nm.get("vars", "(none)"), question=q)

    ck = os.path.join(OUT, "informed_answers.json"); A = json.load(open(ck, encoding="utf-8")) if os.path.exists(ck) else {}
    key = lambda j: f"{j[1]}|{j[0]}|{j[3]}" if T == "gpt" else f"{T}:{j[1]}|{j[0]}|{j[3]}"
    todo = [j for j in jobs if key(j) not in A or str(A[key(j)]["answer"]).startswith("[err")]
    if a.dry_run:
        print(f"to answer: {len(todo)}\n--- example prompt ---\n{msg(todo[0][0], todo[0][4]) if todo else ''}")
        return
    from api_keys import load_keys
    load_keys(("OPENAI_API_KEY",))
    os.environ["PCA_RUN_LOG"] = os.path.join(OUT, "llm_calls_informed.jsonl")
    from llm_client import chat, LLMError
    lock = threading.Lock(); t0 = time.time()

    def one(j):
        try:
            ans = chat(msg(j[0], j[4]), spec=SPEC, temperature=0.3, max_tokens=200, retries=2, stage="informed_answer",
                       meta={"method": j[1], "sample_id": j[0]}).strip()
        except LLMError as e:
            ans = f"[err {e}]"
        with lock:
            A[key(j)] = dict(track=T, sample_id=j[0], method=j[1], amb_type=j[2], order=j[3], question=j[4], answer=ans)

    with ThreadPoolExecutor(8) as ex:
        for i, _ in enumerate(as_completed([ex.submit(one, j) for j in todo])):
            if (i + 1) % 100 == 0:
                with lock:
                    json.dump(A, open(ck, "w", encoding="utf-8"), indent=1)
                print(f"  {i + 1}/{len(todo)} ({time.time() - t0:.0f}s)")
    json.dump(A, open(ck, "w", encoding="utf-8"), indent=1)
    bad = sum(str(v["answer"]).startswith("[err") for v in A.values())
    mine = [v for k, v in A.items() if (":" in k.split("|")[0]) == (T != "gpt") and v.get("track", "gpt") == T]
    # clarification blocks in the same formats PCA and ClarifyGPT used
    B = {}
    for sid in P:
        pq = sorted([v for v in mine if v["sample_id"] == sid and v["method"] == "pca" and not v["answer"].startswith("[err")], key=lambda v: v["order"])
        cq = sorted([v for v in mine if v["sample_id"] == sid and v["method"] == "cg" and not v["answer"].startswith("[err")], key=lambda v: v["order"])
        B[sid] = dict(pca_block=("\n# CLARIFICATIONS:\n" + "".join(f"# [{NAMES[K.index(v['amb_type'])]}] Q: {v['question']}\n#   A: {v['answer']}\n" for v in pq)) if pq else "",
                      cg_block=("\n# CLARIFICATIONS:\n" + "".join(f"# Q: {v['question']}\n#   A: {v['answer']}\n" for v in cq)) if cq else "",
                      n_pca=len(pq), n_cg=len(cq))
    json.dump(B, open(os.path.join(OUT, "informed_dev.json" if T == "gpt" else f"informed_dev_{T}.json"), "w", encoding="utf-8"), indent=1)
    print(f"done: {len(A)} answers, {bad} failed; tasks with PCA Q&A {sum(b['n_pca'] > 0 for b in B.values())}, with ClarifyGPT Q&A {sum(b['n_cg'] > 0 for b in B.values())}")


if __name__ == "__main__":
    main()
