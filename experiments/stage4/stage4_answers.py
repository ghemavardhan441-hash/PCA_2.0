"""Stage 4: leakage-free answer acquisition (developer simulation) + oracle answers (upper bound only).

Developer track: the answerer sees the requirement, the question, and the top-3 repository chunks retrieved for
(prompt + question) with the SAME target masking as Stage 2 (the task's own function never reaches the answerer).
Oracle track: the answerer additionally sees the true CoderEval reference implementation (diagnostic upper bound).
Templates and answerer (gpt-4.1-mini, T = 0.3) are unchanged from the submitted pipeline. Changes vs the submitted run:
target masking in the developer track, and the oracle now receives the real reference implementation (the submitted run
passed the annotation sheet's generated-code column, which is the failed LLM output, not the reference).

    python -I experiments/stage4/stage4_answers.py --index <dir with repo_chunks.pkl> --benchmark <CoderEval4Python.json>
"""
import argparse, json, os, pickle, re, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "experiments"), os.path.join(ROOT, "experiments", "stage2"), os.path.join(ROOT, "PCA_1.0")]
from api_keys import load_keys
from stage2_resolve import Encoder, mask_for, sig_lines

TOPK = 3


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--index", required=True); ap.add_argument("--benchmark", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "stage4")); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    load_keys(("OPENAI_API_KEY",)); os.environ.setdefault("PCA_LOG_DIR", a.out)
    from llm_client import chat, LLMError
    src = open(os.path.join(ROOT, "PCA_1.0", "stage4_answer_elicitation.py"), encoding="utf-8").read()
    ns = {}; exec(src[src.index('DEV_T = """'):src.index("def ask(")], ns)
    DEV_T, ORACLE_T = ns["DEV_T"], ns["ORACLE_T"]

    def ask(msg, kind):
        try:
            return chat(msg, role="answerer", temperature=0.3, max_tokens=300, retries=3, stage=f"stage4_{kind}").strip()
        except LLMError as e:
            return f"[err {e}]"

    Q = json.load(open(os.path.join(ROOT, "outputs", "stage3", "questions.json"), encoding="utf-8"))
    plan = json.load(open(os.path.join(ROOT, "outputs", "stage3", "stage3_plan.json"), encoding="utf-8"))
    ann = pd.read_excel(os.path.join(ROOT, "data", "annotations_LABELED.xlsx"))
    ce = {r["_id"]: r for r in json.load(open(a.benchmark, encoding="utf-8"))["RECORDS"]}
    C = pickle.load(open(os.path.join(a.index, "repo_chunks.pkl"), "rb")); EM = pickle.load(open(os.path.join(a.index, "repo_embeddings.pkl"), "rb"))
    enc = Encoder()
    ck = os.path.join(a.out, "answers.json"); A = json.load(open(ck, encoding="utf-8")) if os.path.exists(ck) else {}
    todo = [k for k, v in Q.items() if k not in A and not str(v["q_generated"]).startswith("[")]
    print(f"{len(Q)} questions, {len(todo)} to answer")
    masks, leaks, t0 = {}, 0, time.time()
    prep = []
    qtexts = []
    for qk in todo:
        row = qk.rsplit("_", 1)[0]; sid = plan[row]["sample_id"]
        qtexts.append(f"{str(ann.loc[int(row), 'prompt'])[:800]} {Q[qk]['q_generated']}")
    QE = enc(qtexts) if todo else None
    for i, qk in enumerate(todo):
        row = qk.rsplit("_", 1)[0]; sid = plan[row]["sample_id"]; task = ce[sid]; repo = task["project"]; ctx = []
        if repo in C:
            if sid not in masks:
                masks[sid] = mask_for(task, C[repo])
            sims = np.where(masks[sid], -np.inf, EM[repo] @ QE[i])
            ctx = [{"file": C[repo][j]["file"], "code": C[repo][j]["chunk"][:500]} for j in np.argsort(sims)[-TOPK:][::-1]]
        sig = re.compile(r"def\s+" + re.escape(task["name"]) + r"\s*\("); tl = sig_lines(task["code"])
        leaks += any((sig.search(c["code"]) and c["file"].replace("\\", "/").endswith(task["file_path"])) or
                     (tl and len(tl & sig_lines(c["code"])) >= min(3, len(tl))) for c in ctx)
        prep.append((qk, row, sid, task, ctx))
    print(f"retrieval done ({time.time() - t0:.0f}s); developer contexts revealing the target: {leaks}", flush=True)
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import threading
    lock = threading.Lock()

    def work(item):
        qk, row, sid, task, ctx = item
        prompt = str(ann.loc[int(row), "prompt"]); question = Q[qk]["q_generated"]
        ctx_txt = "\n\n".join(f"# {c['file']}\n{c['code']}" for c in ctx) or "(none)"
        dev = ask(DEV_T.format(prompt=prompt[:2000], question=question, ctx=ctx_txt[:3000]), "dev_answer")
        an = str(ann.loc[int(row), "analyze"]) if pd.notna(ann.loc[int(row), "analyze"]) else ""
        ora = ask(ORACLE_T.format(prompt=prompt[:1500], question=question, code=task["code"][:2000], analyze=an[:1000]), "oracle_answer")
        return qk, dict(row=int(row), sample_id=sid, amb_type=Q[qk]["amb_type"], question=question, dev_answer=dev,
                        oracle_answer=ora, dev_context_files=[c["file"] for c in ctx])

    done = 0
    with ThreadPoolExecutor(8) as ex:
        for fut in as_completed([ex.submit(work, it) for it in prep]):
            qk, r = fut.result()
            with lock:
                A[qk] = r; done += 1
                if done % 40 == 0:
                    json.dump(A, open(ck, "w", encoding="utf-8"), indent=1); print(f"  {done}/{len(prep)} ({time.time() - t0:.0f}s)", flush=True)
    json.dump(A, open(ck, "w", encoding="utf-8"), indent=1)
    bad = sum(str(v["dev_answer"]).startswith("[err") or str(v["oracle_answer"]).startswith("[err") for v in A.values())
    json.dump({"answers": len(A), "failed": bad, "dev_context_chunks_revealing_target_this_run": leaks},
              open(os.path.join(a.out, "leak_check.json"), "w"), indent=1)
    print(f"done: {len(A)} answered, {bad} failed, developer contexts revealing the target: {leaks}")


if __name__ == "__main__":
    main()
