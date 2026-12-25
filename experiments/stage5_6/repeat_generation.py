"""Repeat code generation for baseline and PCA (independent runs r = 2, 3; same prompts, model, T = 0.2) for mean +- SD.
    python -I experiments/stage5_6/repeat_generation.py --reps 2 3
Writes outputs/stage6/harness/rep<r>-<condition>_<track>.jsonl.
"""
import argparse, json, os, sys, threading
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "experiments"), os.path.join(ROOT, "PCA_1.0"), HERE]
import build_and_generate as BG
from api_keys import load_keys


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", nargs="+", type=int, default=[2, 3]); a = ap.parse_args()
    o6 = os.path.join(ROOT, "outputs", "stage6"); os.environ["PCA_RUN_LOG"] = os.path.join(o6, "llm_calls_repeats.jsonl")
    load_keys(("OPENAI_API_KEY", "GEMINI_API_KEY", "SARVAM_API_KEY"))
    from llm_client import chat, LLMError
    P = json.load(open(os.path.join(ROOT, "outputs", "stage5", "clarified_prompts.json"), encoding="utf-8"))
    ck = os.path.join(o6, "codegen_repeats.json"); G = json.load(open(ck, encoding="utf-8")) if os.path.exists(ck) else {}
    lock = threading.Lock()

    def text_for(p, c):
        if c == "baseline":
            return BG.BASE_T.format(name=p["name"], doc=p["docstring"][:2000])
        return BG.FULL_T.format(name=p["name"], doc=p["docstring"][:2000], context=p["context_block"][:2500], clarifs=p["clarif_block"][:2500])

    def work(job):
        gk, p, c, r = job; model = BG.TRACK_MODELS[p["llm"]]
        try:
            code = BG.clean(chat(text_for(p, c), spec=model, temperature=0.2, max_tokens=800, retries=6, stage="stage6_repeat",
                                 meta={"rep": r, "condition": c}), p["name"])
        except LLMError as e:
            code = f"def {p['name']}():\n    pass  # err {e}"
        return gk, dict(llm=p["llm"], sample_id=p["sample_id"], condition=c, rep=r, model=model, code=code)

    for track, w in (("gpt", 8), ("gemini", 8), ("deepseek", 2)):
        jobs = [(f"{pk}::{c}::r{r}", p, c, r) for r in a.reps for pk, p in P.items() if p["llm"] == track for c in ("baseline", "pca")]
        jobs = [j for j in jobs if j[0] not in G or "pass  # err" in G[j[0]]["code"]]
        print(f"{track}: {len(jobs)} generations", flush=True)
        with ThreadPoolExecutor(w) as ex:
            for gk, v in ex.map(work, jobs):
                with lock:
                    G[gk] = v
        json.dump(G, open(ck, "w", encoding="utf-8"), indent=1)
    hz = os.path.join(o6, "harness")
    for r in a.reps:
        for c in ("baseline", "pca"):
            for t in BG.TRACK_MODELS:
                with open(os.path.join(hz, f"rep{r}-{c}_{t}.jsonl"), "w", encoding="utf-8", newline="\n") as f:
                    for v in G.values():
                        if v["llm"] == t and v["condition"] == c and v["rep"] == r:
                            f.write(json.dumps({"_id": v["sample_id"], "generate_results": [v["code"]]}) + "\n")
    print(f"done: {len(G)} generations, {sum('pass  # err' in v['code'] for v in G.values())} failed", flush=True)


if __name__ == "__main__":
    main()
