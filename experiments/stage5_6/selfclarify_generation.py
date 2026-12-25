"""Ablation condition 'generic self-clarification' (paper Table 11 / Fig. 10): the model is told to identify and resolve
missing information itself with standard assumptions; no repository context, no clarification Q&A. Same models, T = 0.2.
Prompt copied verbatim from the submitted ablation (exp12_ablation.py, SELFCLARIFY_T).
    python -I experiments/stage5_6/selfclarify_generation.py
Writes outputs/stage6/harness/selfclar_<track>.jsonl
"""
import json, os, sys, threading
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "experiments"), os.path.join(ROOT, "PCA_1.0"), HERE]
import build_and_generate as BG
from api_keys import load_keys

SELFCLARIFY_T = """You are an expert Python developer. Before implementing, first silently identify any missing or ambiguous information in the specification below (unclear behavior, parameter types, required dependencies, or project conventions), resolve them using reasonable standard assumptions, and then implement.

Function name: {name}

Docstring:
{doc}

Output ONLY the complete function definition (def ... with full body), no explanations, no markdown.
Write the complete function:"""


def main():
    o6 = os.path.join(ROOT, "outputs", "stage6"); os.environ["PCA_RUN_LOG"] = os.path.join(o6, "llm_calls_selfclarify.jsonl")
    load_keys(("OPENAI_API_KEY", "GEMINI_API_KEY", "SARVAM_API_KEY"))
    from llm_client import chat, LLMError
    P = json.load(open(os.path.join(ROOT, "outputs", "stage5", "clarified_prompts.json"), encoding="utf-8"))
    ck = os.path.join(o6, "codegen_selfclarify.json"); G = json.load(open(ck, encoding="utf-8")) if os.path.exists(ck) else {}
    lock = threading.Lock()

    def work(job):
        pk, p = job; model = BG.TRACK_MODELS[p["llm"]]
        try:
            code = BG.clean(chat(SELFCLARIFY_T.format(name=p["name"], doc=p["docstring"][:2000]), spec=model, temperature=0.2,
                                 max_tokens=800, retries=6, stage="stage6_selfclarify"), p["name"])
        except LLMError as e:
            code = f"def {p['name']}():\n    pass  # err {e}"
        return pk, dict(llm=p["llm"], sample_id=p["sample_id"], model=model, code=code)

    for track, w in (("gpt", 8), ("gemini", 8), ("deepseek", 2)):
        jobs = [(pk, p) for pk, p in P.items() if p["llm"] == track and (pk not in G or "pass  # err" in G[pk]["code"])]
        print(f"{track}: {len(jobs)} generations", flush=True)
        with ThreadPoolExecutor(w) as ex:
            for pk, v in ex.map(work, jobs):
                with lock:
                    G[pk] = v
        json.dump(G, open(ck, "w", encoding="utf-8"), indent=1)
    for t in BG.TRACK_MODELS:
        with open(os.path.join(o6, "harness", f"selfclar_{t}.jsonl"), "w", encoding="utf-8", newline="\n") as f:
            for v in G.values():
                if v["llm"] == t:
                    f.write(json.dumps({"_id": v["sample_id"], "generate_results": [v["code"]]}) + "\n")
    print(f"done: {len(G)} generations, {sum('pass  # err' in v['code'] for v in G.values())} failed", flush=True)


if __name__ == "__main__":
    main()
