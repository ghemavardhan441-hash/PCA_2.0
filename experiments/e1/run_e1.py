"""E1 (method comparison) + E2 (stronger generators) on one matched CoderEval task list.

Tasks: the 152 tasks of the GPT-4.1-mini track (one shared PCA clarified prompt per task, outputs/stage5); results are
reported on the eligible subset (the reference passes the harness). Same decoding for every method: T = 0.2, n = 1,
output limit 800 tokens for gpt-4.1-mini (as in the main runs; 1.3% hit it), 2048 for gpt-4.1 and 16384 for
Gemini 3.1 Pro (its reasoning tokens count against the limit). A response with no function definition is retried up to 2
times (format failure only; no test feedback is ever used). Same rules for every method of a generator. Same masked repository
index (PCA_1.0/results/stage2) and the same target masking (stage2_resolve.mask_for) for every retrieval method.

Methods
  direct      docstring prompt (BASE_T), no PCA step.
  rag         Standard RAG: top-3 masked chunks for the query "name + docstring", 400 chars each (PCA shows <= 4 x 400).
  repocoder   RepoCoder (Zhang et al., EMNLP 2023), 2 iterations: iteration 1 = the rag generation of the same generator
              and run; iteration 2 re-retrieves top-3 masked chunks with "docstring + iteration-1 code" and generates again.
  clarifygpt  ClarifyGPT adaptation (experiments/e1/clarifygpt_adapt.py): docstring + its Q&A, no repository snippets.
  pca         full PCA: docstring + PCA context block + PCA clarifications (outputs/stage5, GPT track).
  pcafix      fix for the E1 root cause (verified_runs/ROOT_CAUSE_E1.md): the rag context (plain "name + docstring" query,
              top-3, always shown, no type keywords, no theta gate) + the unchanged PCA clarifications.
  pcafix_rc   the repocoder iteration-2 context of the same generator and run + the unchanged PCA clarifications.
  Both reuse PCA's existing questions and answers, so they cost one generation call per task and run.
Generators
  gpt41mini   openai:gpt-4.1-mini (verified original; direct and pca reuse the existing three runs)
  gpt41       openai:gpt-4.1
  gem4neon    gemini:gemini-4-neon (Gemini 3.1 Pro Preview was planned but is capped at 250 requests/day on this key)
    python -I experiments/e1/run_e1.py --benchmark <json> --index PCA_1.0/results/stage2 [--gens ...] [--methods ...] [--runs 1,2,3] [--limit N]
Writes outputs/e1/codegen_e1.json and outputs/e1/harness/<method>r<run>_<gen>.jsonl
"""
import argparse, json, os, pickle, shutil, sys, threading, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "experiments"), os.path.join(ROOT, "experiments", "stage2"), os.path.join(ROOT, "experiments", "stage5_6"), os.path.join(ROOT, "PCA_1.0")]
from build_and_generate import BASE_T, FULL_T, clean
from stage2_resolve import Encoder, mask_for

GENS = {"gpt41mini": ("openai:gpt-4.1-mini", 800), "gpt41": ("openai:gpt-4.1", 2048), "gem31pro": ("gemini:gemini-3.1-pro-preview", 16384),
        "gem4neon": ("gemini:gemini-4-neon", 16384), "deepseek": ("sarvam:deepseekv4.1-flash-1214", 800),
        "gem35lite": ("gemini:gemini-3.5-flash-lite", 800)}  # the model the original Gemini track actually returned
WORKERS = {"openai": 8, "gemini": 16, "sarvam": 2}
OUT = os.path.join(ROOT, "outputs", "e1"); HZ = os.path.join(OUT, "harness"); OLD = os.path.join(ROOT, "outputs", "stage6", "harness")


def rag_block(chunks):
    if not chunks:
        return ""
    return "\n# RELEVANT REPOSITORY CONTEXT:\n" + "".join(f"# from {c['file']}:\n" + "".join(f"#   {ln}\n" for ln in c["chunk"][:400].split("\n")) for c in chunks)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--benchmark", required=True); ap.add_argument("--index", required=True)
    ap.add_argument("--gens", default="gpt41mini,gpt41,gem31pro"); ap.add_argument("--methods", default="direct,rag,repocoder,clarifygpt,pca")
    ap.add_argument("--runs", default="1,2,3"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--dry-run", action="store_true", help="build and save the prompts, call no API")
    ap.add_argument("--workers", type=int, default=0, help="override parallel calls (0 = provider default)")
    ap.add_argument("--min-interval", type=float, default=0.0, help="seconds between call starts (free-tier throttle)")
    ap.add_argument("--track", default="gpt", help="task track (clarified prompts and questions): gpt, deepseek or gemini")
    ap.add_argument("--suffix", default="", help="separate checkpoint and call log, for a second process running other generators"); a = ap.parse_args()
    gens, methods, runs = a.gens.split(","), a.methods.split(","), [int(x) for x in a.runs.split(",")]
    os.makedirs(HZ, exist_ok=True)
    ce = {r["_id"]: r for r in json.load(open(a.benchmark, encoding="utf-8"))["RECORDS"]}
    P = {p["sample_id"]: p for p in json.load(open(os.path.join(ROOT, "outputs", "stage5", "clarified_prompts.json"), encoding="utf-8")).values() if p["llm"] == a.track}
    sids = sorted(P)[: a.limit or None]
    CG = json.load(open(os.path.join(OUT, "clarifygpt.json"), encoding="utf-8")) if "clarifygpt" in methods else {}
    INF = json.load(open(os.path.join(OUT, "informed_dev.json" if a.track == "gpt" else f"informed_dev_{a.track}.json"), encoding="utf-8")) if any(m.endswith("inf") or "inf_" in m for m in methods) else {}
    C = pickle.load(open(os.path.join(a.index, "repo_chunks.pkl"), "rb")); EM = pickle.load(open(os.path.join(a.index, "repo_embeddings.pkl"), "rb"))
    enc = Encoder(); masks = {s: (mask_for(ce[s], C[ce[s]["project"]]) if ce[s]["project"] in C else None) for s in sids}

    def retrieve(sid, query_vec):
        repo = ce[sid]["project"]
        if repo not in C:
            return []
        sims = np.where(masks[sid], -np.inf, EM[repo] @ query_vec)
        return [C[repo][j] | {"sim": float(sims[j])} for j in np.argsort(sims)[-3:][::-1]]

    QV = enc([f"{ce[s]['name']} {ce[s]['docstring'][:1500]}" for s in sids]); RAG = {s: retrieve(s, v) for s, v in zip(sids, QV)}
    from api_keys import load_keys
    load_keys(tuple({"openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY", "sarvam": "SARVAM_API_KEY"}[GENS[g][0].split(":")[0]] for g in gens))
    os.environ.setdefault("PCA_LOG_DIR", OUT); os.environ["PCA_RUN_LOG"] = os.path.join(OUT, f"llm_calls_e1{a.suffix}.jsonl")
    from llm_client import chat, LLMError
    ck = os.path.join(OUT, f"codegen_e1{a.suffix}.json"); G = json.load(open(ck, encoding="utf-8")) if os.path.exists(ck) else {}
    lock = threading.Lock()

    def prompt(m, sid, extra=None):
        rec = ce[sid]; doc = rec["docstring"][:2000]
        if m == "direct":
            return BASE_T.format(name=rec["name"], doc=doc)
        if m == "rag":
            return FULL_T.format(name=rec["name"], doc=doc, context=rag_block(RAG[sid]), clarifs="")
        if m == "repocoder":
            return FULL_T.format(name=rec["name"], doc=doc, context=rag_block(extra), clarifs="")
        if m == "pcafix":
            return FULL_T.format(name=rec["name"], doc=doc, context=rag_block(RAG[sid]), clarifs=P[sid]["clarif_block"][:2500])
        if m == "pcafix_rc":
            return FULL_T.format(name=rec["name"], doc=doc, context=rag_block(extra), clarifs=P[sid]["clarif_block"][:2500])
        if m == "pcainf":  # fixed retrieval + informed simulated developer (informed_dev.py)
            return FULL_T.format(name=rec["name"], doc=doc, context=rag_block(RAG[sid]), clarifs=INF[sid]["pca_block"][:2500])
        if m == "pcainf_rc":
            return FULL_T.format(name=rec["name"], doc=doc, context=rag_block(extra), clarifs=INF[sid]["pca_block"][:2500])
        if m == "clarifygptinf":  # ClarifyGPT questions, same informed developer
            return FULL_T.format(name=rec["name"], doc=doc, context="", clarifs=INF[sid]["cg_block"][:2500])
        if m == "clarifygpt":
            return FULL_T.format(name=rec["name"], doc=doc, context="", clarifs=CG[sid]["clarif_block"][:2500])
        p = P[sid]
        return FULL_T.format(name=rec["name"], doc=doc, context=p["context_block"][:2500], clarifs=p["clarif_block"][:2500])

    def gen(g, m, sid, r, extra=None):
        k = f"{g}::{m}::{sid}::r{r}"
        if k in G and "pass  # err" not in G[k]["code"]:
            return G[k]
        spec, mt = GENS[g]
        code = None
        for attempt in range(3):
            try:
                throttle()
                txt = chat(prompt(m, sid, extra), spec=spec, temperature=0.2, max_tokens=mt, retries=6, stage="e1",
                           meta={"task_id": sid, "generator": g, "condition": m, "rep": r, "format_attempt": attempt})
            except LLMError as e:
                code = f"def {ce[sid]['name']}():\n    pass  # err {e}"; break
            code = clean(txt, ce[sid]["name"])
            if code.lstrip().startswith(("def ", "async def ", "@")):
                break
        v = dict(gen=g, method=m, sample_id=sid, run=r, model=spec, code=code)
        with lock:
            G[k] = v
        return v

    ORIG = {"gpt41mini": "gpt", "deepseek": "deepseek", "gem35lite": "gemini"}
    pace = {"next": 0.0}

    def throttle():
        if a.min_interval <= 0:
            return
        with lock:
            wait = pace["next"] - time.time(); pace["next"] = max(pace["next"], time.time()) + a.min_interval
        if wait > 0:
            time.sleep(wait)  # generators whose direct / pca runs exist from the main experiment

    def reuse_old(g, m, r):  # original-generator direct / pca = the existing three runs
        t = ORIG[g]
        f = os.path.join(OLD, (f"{'baseline' if m == 'direct' else 'pca'}_{t}" if r == 1 else f"rep{r}-{'baseline' if m == 'direct' else 'pca'}_{t}") + ".jsonl")
        return f if os.path.exists(f) else None

    t0 = time.time()
    for g in gens:
        prov = GENS[g][0].split(":")[0]
        # phase 1: everything except repocoder iteration 2
        IT2 = [m for m in methods if m in ("repocoder", "pcafix_rc", "pcainf_rc")]
        jobs = [(g, m, s, r) for m in methods if m not in IT2 for r in runs for s in sids
                if not (g in ORIG and m in ("direct", "pca") and reuse_old(g, m, r))]
        if IT2:
            jobs += [(g, "rag", s, r) for r in runs for s in sids if (g, "rag", s, r) not in jobs]
        if a.dry_run:
            dry = {f"{g}::{m}::{s}::r{r}": prompt(m, s) for g_, m, s, r in jobs if m != "rag" or "rag" in methods}
            if IT2:
                it2 = [(s, r) for r in runs for s in sids]
                qv = enc([f"{ce[s]['docstring'][:800]}\n{G[f'{g}::rag::{s}::r{r}']['code'][:1200]}" for s, r in it2])
                for (s, r), v in zip(it2, qv):
                    for m in IT2:
                        dry[f"{g}::{m}::{s}::r{r}"] = prompt(m, s, retrieve(s, v))
            json.dump(dry, open(os.path.join(OUT, f"dryrun_prompts_{g}.json"), "w", encoding="utf-8"), indent=1)
            print(f"[{g}] dry run: {len(dry)} prompts saved, no API calls", flush=True)
            continue
        print(f"[{g}] phase 1: {len(jobs)} generations", flush=True)
        with ThreadPoolExecutor(a.workers or WORKERS[prov]) as ex:
            for i, _ in enumerate(as_completed([ex.submit(gen, *j) for j in jobs])):
                if (i + 1) % 100 == 0:
                    with lock:
                        json.dump(G, open(ck, "w", encoding="utf-8"), indent=1)
                    print(f"  {i + 1}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
        if IT2:
            it2 = [(s, r) for r in runs for s in sids]
            qv = enc([f"{ce[s]['docstring'][:800]}\n{G[f'{g}::rag::{s}::r{r}']['code'][:1200]}" for s, r in it2])
            ctx = {(s, r): retrieve(s, v) for (s, r), v in zip(it2, qv)}
            print(f"[{g}] iteration 2 ({', '.join(IT2)}): {len(it2) * len(IT2)} generations", flush=True)
            with ThreadPoolExecutor(a.workers or WORKERS[prov]) as ex:
                list(ex.map(lambda x: gen(g, x[0], x[1][0], x[1][1], ctx[x[1]]), [(m, sr) for m in IT2 for sr in it2]))
        json.dump(G, open(ck, "w", encoding="utf-8"), indent=1)
        for m in methods:
            for r in runs:
                dst = os.path.join(HZ, f"{m}r{r}_{g}.jsonl")
                old = reuse_old(g, m, r) if g in ORIG and m in ("direct", "pca") else None
                if old:
                    shutil.copyfile(old, dst)
                    if os.path.exists(old + "_out.jsonl"):
                        shutil.copyfile(old + "_out.jsonl", dst + "_out.jsonl")
                    continue
                with open(dst, "w", encoding="utf-8", newline="\n") as f:
                    for s in sids:
                        v = G.get(f"{g}::{m}::{s}::r{r}")
                        if v:
                            f.write(json.dumps({"_id": s, "generate_results": [v["code"]]}) + "\n")
    print(f"done: {len(G)} generations stored, {sum('pass  # err' in v['code'] for v in G.values())} failed")


if __name__ == "__main__":
    main()
