"""Diagnostic: effect of giving the function SIGNATURE (CoderEval's standard prompt = signature + docstring) to both the
baseline and the PCA prompt. Same templates otherwise, same T = 0.2 / 800 tokens / n = 1, PCA blocks from outputs/stage5.
    python -I experiments/diag/signature_probe.py --benchmark <CoderEval4Python.json> --track gpt
Writes outputs/diag/harness/sig_<cond>_<track>.jsonl (score with run_harness.py --dir outputs/diag/harness).
"""
import argparse, ast, json, os, sys, threading
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "experiments"), os.path.join(ROOT, "experiments", "stage5_6"), os.path.join(ROOT, "PCA_1.0")]
from build_and_generate import clean, TRACK_MODELS, KEYS

BASE_T = """Complete the following Python function based on its docstring. Output ONLY the complete function definition, no explanations, no markdown.

Function signature:
{sig}

Docstring:
{doc}

Write the complete function:"""
FULL_T = """Complete the following Python function. Output ONLY the complete function definition, no explanations, no markdown.

Function signature:
{sig}

Docstring:
{doc}
{context}{clarifs}
Write the complete function:"""


def signature(code, name):
    """The `def ...:` header of the reference (decorators excluded, multi-line headers joined), body not included."""
    src = code if isinstance(code, str) else "\n".join(code)
    lines = src.split("\n"); ind = min(len(l) - len(l.lstrip()) for l in lines if l.strip())
    src = "\n".join(l[ind:] for l in lines)
    fn = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name)
    body0 = fn.body[0].lineno
    head = "\n".join(src.split("\n")[fn.lineno - 1:body0 - 1]).rstrip()
    if not head.endswith(":"):  # one-line def with body on same line, or docstring on header line
        head = head[:head.rfind(":") + 1]
    return " ".join(x.strip() for x in head.split("\n"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--benchmark", required=True); ap.add_argument("--track", default="gpt")
    ap.add_argument("--conds", default="baseline,pca"); a = ap.parse_args()
    ce = {r["_id"]: r for r in json.load(open(a.benchmark, encoding="utf-8"))["RECORDS"]}
    P = json.load(open(os.path.join(ROOT, "outputs", "stage5", "clarified_prompts.json"), encoding="utf-8"))
    from api_keys import load_keys
    model = TRACK_MODELS[a.track]; load_keys((KEYS[model.split(":")[0]],))
    out = os.path.join(ROOT, "outputs", "diag"); os.makedirs(os.path.join(out, "harness"), exist_ok=True); os.environ.setdefault("PCA_LOG_DIR", out)
    from llm_client import chat, LLMError
    ck = os.path.join(out, "signature_codegen.json"); G = json.load(open(ck, encoding="utf-8")) if os.path.exists(ck) else {}
    jobs = []
    for pk, p in P.items():
        if p["llm"] != a.track:
            continue
        sig = signature(ce[p["sample_id"]]["code"], p["name"]); doc = p["docstring"][:2000]
        for c in a.conds.split(","):
            txt = BASE_T.format(sig=sig, doc=doc) if c == "baseline" else FULL_T.format(sig=sig, doc=doc, context=p["context_block"][:2500], clarifs=p["clarif_block"][:2500])
            if f"{pk}::{c}" not in G:
                jobs.append((f"{pk}::{c}", p, c, txt))
    print(len(jobs), "generations", flush=True); lock = threading.Lock()

    def work(j):
        k, p, c, txt = j
        try:
            code = clean(chat(txt, spec=model, temperature=0.2, max_tokens=800, retries=6, stage="diag_signature",
                              meta={"task_id": p["sample_id"], "track": a.track, "condition": "sig_" + c}), p["name"])
        except LLMError as e:
            code = f"def {p['name']}():\n    pass  # err {e}"
        with lock:
            G[k] = dict(llm=a.track, sample_id=p["sample_id"], cond=c, code=code)

    with ThreadPoolExecutor(8 if a.track != "deepseek" else 2) as ex:
        list(ex.map(work, jobs))
    json.dump(G, open(ck, "w", encoding="utf-8"), indent=1)
    for c in a.conds.split(","):
        with open(os.path.join(out, "harness", f"sig_{c}_{a.track}.jsonl"), "w", encoding="utf-8", newline="\n") as f:
            for v in G.values():
                if v["llm"] == a.track and v["cond"] == c:
                    f.write(json.dumps({"_id": v["sample_id"], "generate_results": [v["code"]]}) + "\n")
    print("done")


if __name__ == "__main__":
    main()
