"""E1 competitor: ClarifyGPT (Mu et al., FSE 2024), documented adaptation. Clarification stage only (generator-independent).

ClarifyGPT: sample several solutions, run them on generated test inputs, and ask clarifying questions only when their
outputs disagree; questions target the disagreement; the user's answers are appended to the requirement.
Adaptation for repository-level CoderEval functions, which cannot be executed outside their repository:
  1. sample 3 solutions with gpt-4.1-mini (T = 0.8) from the docstring prompt;
  2. consistency check by an LLM judge (gpt-4.1-mini, T = 0) instead of execution on generated inputs: SAME or DIFFERENT;
  3. if DIFFERENT: up to 3 clarifying questions about the behavioural differences (same question budget as PCA, k = 3);
  4. answers from the SAME simulated developer as PCA (gpt-4.1-mini, same DEV_T template, masked top-3 repository chunks);
  5. the Q&A is appended to the requirement (no repository snippets are given to the generator).
All clarification calls use gpt-4.1-mini, exactly like PCA's question generator and answerer, so both methods spend the
same model on clarification and differ only in how they decide what to ask.
    python -I experiments/e1/clarifygpt_adapt.py --benchmark <json> --index PCA_1.0/results/stage2
Writes outputs/e1/clarifygpt.json  {sample_id: {consistent, differences, questions, answers, clarif_block}}
"""
import argparse, json, os, pickle, re, sys, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "experiments"), os.path.join(ROOT, "experiments", "stage2"), os.path.join(ROOT, "experiments", "stage5_6"), os.path.join(ROOT, "PCA_1.0")]
from build_and_generate import BASE_T, clean
from stage2_resolve import Encoder, mask_for

JUDGE_T = """Below are three candidate implementations of the same Python function, written from the same docstring.

DOCSTRING:
{doc}

{sols}

Do these implementations behave the same for every valid input (same return values, same exceptions, same side effects)?
Answer on the first line with exactly SAME or DIFFERENT. If DIFFERENT, list the behavioural differences (at most 5 short bullets)."""
QUEST_T = """A user asked for a Python function with this requirement:

FUNCTION: {name}
REQUIREMENT:
{doc}

Different implementations written from this requirement behave differently:
{diffs}

Ask the user clarifying questions that would resolve these differences. Ask at most 3 questions, one per line, each ending with "?". Output only the questions."""


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--benchmark", required=True); ap.add_argument("--index", required=True)
    ap.add_argument("--track", default="gpt"); a = ap.parse_args()
    out = os.path.join(ROOT, "outputs", "e1"); os.makedirs(out, exist_ok=True)
    ce = {r["_id"]: r for r in json.load(open(a.benchmark, encoding="utf-8"))["RECORDS"]}
    P = json.load(open(os.path.join(ROOT, "outputs", "stage5", "clarified_prompts.json"), encoding="utf-8"))
    sids = sorted(p["sample_id"] for p in P.values() if p["llm"] == a.track)
    from api_keys import load_keys
    load_keys(("OPENAI_API_KEY",)); os.environ.setdefault("PCA_LOG_DIR", out); os.environ["PCA_RUN_LOG"] = os.path.join(out, "llm_calls_clarifygpt.jsonl")
    from llm_client import chat, LLMError
    src = open(os.path.join(ROOT, "PCA_1.0", "stage4_answer_elicitation.py"), encoding="utf-8").read()
    ns = {}; exec(src[src.index('DEV_T = """'):src.index("def ask(")], ns); DEV_T = ns["DEV_T"]
    C = pickle.load(open(os.path.join(a.index, "repo_chunks.pkl"), "rb")); EM = pickle.load(open(os.path.join(a.index, "repo_embeddings.pkl"), "rb"))
    enc = Encoder(); ck = os.path.join(out, "clarifygpt.json"); R = json.load(open(ck, encoding="utf-8")) if os.path.exists(ck) else {}
    M = "openai:gpt-4.1-mini"; lock = threading.Lock()

    def call(msg, t, mt, stage):
        return chat(msg, spec=M, temperature=t, max_tokens=mt, retries=4, stage=stage).strip()

    def stage_a(sid):  # sampling + judge + questions (no repository access)
        rec = ce[sid]; doc = rec["docstring"][:2000]
        sols = [clean(call(BASE_T.format(name=rec["name"], doc=doc), 0.8, 800, "clarifygpt_sample"), rec["name"]) for _ in range(3)]
        j = call(JUDGE_T.format(doc=doc, sols="\n\n".join(f"IMPLEMENTATION {k + 1}:\n{s[:1500]}" for k, s in enumerate(sols))), 0.0, 300, "clarifygpt_judge")
        consistent = j.split("\n")[0].strip().upper().startswith("SAME")
        qs = []
        if not consistent:
            q = call(QUEST_T.format(name=rec["name"], doc=doc, diffs="\n".join(j.split("\n")[1:])[:1500]), 0.3, 250, "clarifygpt_questions")
            qs = [l.strip(" -*0123456789.") for l in q.split("\n") if l.strip().endswith("?")][:3]
        return dict(consistent=consistent, judge=j, questions=qs)

    todo = [s for s in sids if s not in R]
    print(f"{len(sids)} tasks, {len(todo)} to clarify", flush=True)
    with ThreadPoolExecutor(8) as ex:
        for sid, r in zip(todo, ex.map(lambda s: (s, stage_a(s)), todo)):
            R[sid] = r[1]
    # answers: same simulated developer, same masked retrieval as PCA Stage 4
    need = [(sid, q) for sid, r in R.items() for q in r["questions"] if "answers" not in r]
    if need:
        QE = enc([f"{ce[s]['docstring'][:800]} {q}" for s, q in need]); masks = {}; items = []
        for (sid, q), e in zip(need, QE):
            t = ce[sid]; repo = t["project"]; ctx = []
            if repo in C:
                if sid not in masks:
                    masks[sid] = mask_for(t, C[repo])
                sims = np.where(masks[sid], -np.inf, EM[repo] @ e)
                ctx = [{"file": C[repo][j]["file"], "code": C[repo][j]["chunk"][:500]} for j in np.argsort(sims)[-3:][::-1]]
            items.append((sid, q, ctx))

        def ans(it):
            sid, q, ctx = it
            msg = DEV_T.format(prompt=ce[sid]["docstring"][:1500], question=q, ctx="\n\n".join(f"# {c['file']}\n{c['code']}" for c in ctx) or "(none)")
            try:
                return sid, q, call(msg, 0.3, 300, "clarifygpt_answer")
            except LLMError as e:
                return sid, q, f"[err {e}]"
        A = {}
        with ThreadPoolExecutor(8) as ex:
            for sid, q, an in ex.map(ans, items):
                A.setdefault(sid, {})[q] = an
        for sid, r in R.items():
            if "answers" not in r:
                r["answers"] = [A.get(sid, {}).get(q, "") for q in r["questions"]]
    for sid, r in R.items():
        qa = [(q, an) for q, an in zip(r["questions"], r.get("answers", [])) if an and not an.startswith("[err")]
        r["clarif_block"] = ("\n# CLARIFICATIONS:\n" + "".join(f"# Q: {q}\n#   A: {an}\n" for q, an in qa)) if qa else ""
    json.dump(R, open(ck, "w", encoding="utf-8"), indent=1)
    n = len(R); inc = sum(not r["consistent"] for r in R.values())
    print(f"done: {n} tasks; judged inconsistent {inc} ({100 * inc / n:.0f}%); questions {sum(len(r['questions']) for r in R.values())}; "
          f"with clarifications {sum(bool(r['clarif_block']) for r in R.values())}")


if __name__ == "__main__":
    main()
