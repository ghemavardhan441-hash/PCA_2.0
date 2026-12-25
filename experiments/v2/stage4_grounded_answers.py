"""PCA v2, fix A: grounded developer answers.

Same answerer (gpt-4.1-mini, T = 0.3), same masked top-3 repository retrieval as Stage 4, but
  1. retrieval uses the snapshot index (outputs/v2/index), snippets cut on whole lines;
  2. the answer template no longer forbids "I don't know": the answerer may name a function, class, attribute or module
     only if it appears in the prompt or the repository code shown, and otherwise says the code shown does not specify it;
  3. every answer is checked automatically (experiments/v2/grounding.py) against the repository snapshot with the target
     function removed. An answer naming something that does not exist gets one retry; sentences still naming such things
     are dropped.
Oracle answers are not produced here (upper bound only; run with --oracle to add them).

    python -I experiments/v2/stage4_grounded_answers.py --benchmark path/to/CoderEval4Python.json
"""
import argparse, json, os, pickle, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [HERE, os.path.join(ROOT, "experiments"), os.path.join(ROOT, "experiments", "stage2"), os.path.join(ROOT, "PCA_1.0")]
from api_keys import load_keys
from stage2_resolve import Encoder, mask_for, sig_lines
from grounding import ungrounded

V2 = os.path.join(ROOT, "outputs", "v2"); TOPK = 3

DEV_T = """You are the developer who wrote this code-generation prompt. A colleague asks a clarifying question. Answer from your intent and the repository code shown.

PROMPT:
{prompt}

QUESTION:
{question}

RELEVANT REPOSITORY CODE:
{ctx}

Rules:
- Give a direct answer in 2-4 sentences.
- Name a specific function, class, attribute or module only if it appears in the prompt or in the repository code above.
- If the repository code above does not show the detail asked about, say so in one sentence, then state the most reasonable expectation in plain words without inventing names.
ANSWER:"""

RETRY_T = """

Your previous answer named {names}, which do not exist in the prompt or in the repository code shown. Answer again without them, following the rules.
ANSWER:"""


def trim_lines(code, limit):
    out, n = [], 0
    for ln in code.split("\n"):
        if n + len(ln) + 1 > limit and out:
            break
        out.append(ln); n += len(ln) + 1
    return "\n".join(out)


def drop_sentences(ans, names):
    sents = re.split(r"(?<=[.!?])\s+", ans.strip())
    keep = [s for s in sents if not any(nm.split(".")[-1] in s for nm in names)]
    return " ".join(keep).strip() or "The repository code shown does not specify this."


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--benchmark", required=True); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--skeleton", action="store_true", help="v3: also show the target-file skeleton (target removed)")
    ap.add_argument("--out", default=os.path.join(V2, "stage4")); a = ap.parse_args()
    out = a.out; os.makedirs(out, exist_ok=True)
    if a.skeleton:
        sys.path.insert(0, os.path.join(ROOT, "experiments", "v3")); from skeleton import build_skeleton
    load_keys(("OPENAI_API_KEY",)); os.environ.setdefault("PCA_LOG_DIR", out)
    from llm_client import chat, LLMError

    def ask(msg):
        try:
            return chat(msg, role="answerer", temperature=0.3, max_tokens=300, retries=3, stage="v2_stage4_dev_answer").strip()
        except LLMError as e:
            return f"[err {e}]"

    Q = json.load(open(os.path.join(V2, "stage3", "questions.json"), encoding="utf-8"))
    plan = json.load(open(os.path.join(V2, "stage3", "stage3_plan.json"), encoding="utf-8"))
    asked = {f"{k}_{t}" for k, p in plan.items() for t in p["ask"]}
    ann = pd.read_excel(os.path.join(ROOT, "data", "annotations_LABELED.xlsx"))
    ce = {r["_id"]: r for r in json.load(open(a.benchmark, encoding="utf-8"))["RECORDS"]}
    C = pickle.load(open(os.path.join(V2, "index", "repo_chunks.pkl"), "rb")); EM = pickle.load(open(os.path.join(V2, "index", "repo_embeddings.pkl"), "rb"))
    ck = os.path.join(out, "answers.json"); A = json.load(open(ck, encoding="utf-8")) if os.path.exists(ck) else {}
    todo = [k for k in sorted(asked) if k in Q and k not in A and not str(Q[k]["q_generated"]).startswith("[")]
    print(f"{len(asked)} questions in the plan, {len(todo)} to answer", flush=True)
    enc = Encoder(); QE = enc([f"{str(ann.loc[int(k.rsplit('_', 1)[0]), 'prompt'])[:800]} {Q[k]['q_generated']}" for k in todo]) if todo else None
    masks, prep, leaks = {}, [], 0
    for i, qk in enumerate(todo):
        row = qk.rsplit("_", 1)[0]; sid = plan[row]["sample_id"]; task = ce[sid]; repo = task["project"]; ctx = []
        if repo in C and len(C[repo]):
            if sid not in masks:
                masks[sid] = mask_for(task, C[repo])
            sims = np.where(masks[sid], -np.inf, EM[repo] @ QE[i])
            ctx = [{"file": C[repo][j]["file"], "code": trim_lines(C[repo][j]["chunk"], 600)} for j in np.argsort(sims)[-TOPK:][::-1]]
        sig = re.compile(r"def\s+" + re.escape(task["name"]) + r"\s*\("); tl = sig_lines(task["code"])
        leaks += any((sig.search(c["code"]) and c["file"].endswith(task["file_path"])) or (tl and len(tl & sig_lines(c["code"])) >= min(3, len(tl))) for c in ctx)
        prep.append((qk, row, sid, task, ctx))
    print(f"retrieval done; developer contexts revealing the target: {leaks}", flush=True)
    lock = threading.Lock()

    def work(item):
        qk, row, sid, task, ctx = item
        prompt = str(ann.loc[int(row), "prompt"]); question = Q[qk]["q_generated"]
        ctx_txt = "\n\n".join(f"# {c['file']}\n{c['code']}" for c in ctx)[:3000] or "(none)"
        if a.skeleton:
            sk = build_skeleton(task["project"], task["file_path"], task["name"], task["code"])
            if sk:
                ctx_txt = f"# FILE THAT WILL CONTAIN THE FUNCTION ({task['file_path']}, function itself not shown)\n{sk}\n\n" + ctx_txt
        msg = DEV_T.format(prompt=prompt[:2000], question=question, ctx=ctx_txt)
        seen = f"{prompt}\n{question}\n{ctx_txt}"
        first = ask(msg); bad1 = [] if first.startswith("[err") else ungrounded(first, seen, task["project"], task["file_path"], task["name"])
        final, bad2, retried = first, bad1, False
        if bad1:
            retried = True
            final = ask(msg + first + RETRY_T.format(names=", ".join(bad1)))
            bad2 = [] if final.startswith("[err") else ungrounded(final, seen, task["project"], task["file_path"], task["name"])
            if bad2:
                final = drop_sentences(final, bad2)
        return qk, dict(row=int(row), sample_id=sid, amb_type=Q[qk]["amb_type"], question=question, dev_answer=final,
                        first_answer=first, ungrounded_first=bad1, ungrounded_after_retry=bad2, retried=retried,
                        dev_context_files=[c["file"] for c in ctx])

    t0 = time.time(); done = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for fut in as_completed([ex.submit(work, it) for it in prep]):
            qk, r = fut.result()
            with lock:
                A[qk] = r; done += 1
                if done % 40 == 0:
                    json.dump(A, open(ck, "w", encoding="utf-8"), indent=1); print(f"  {done}/{len(prep)} ({time.time() - t0:.0f}s)", flush=True)
    json.dump(A, open(ck, "w", encoding="utf-8"), indent=1)
    s = dict(answers=len(A), failed=sum(str(v["dev_answer"]).startswith("[err") for v in A.values()),
             ungrounded_first=sum(bool(v["ungrounded_first"]) for v in A.values()), retried=sum(v["retried"] for v in A.values()),
             still_ungrounded_after_retry=sum(bool(v["ungrounded_after_retry"]) for v in A.values()), dev_contexts_revealing_target=leaks)
    json.dump(s, open(os.path.join(out, "grounding_summary.json"), "w"), indent=1); print("done:", s)


if __name__ == "__main__":
    main()
