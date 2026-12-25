"""Root cause: why do Standard RAG and RepoCoder beat PCA in E1?  (offline, no API calls)

For each of the 152 E1 tasks it rebuilds exactly what each method showed the generator:
  rag        top-3 masked chunks for "name + docstring", 400 chars each     (as experiments/e1/run_e1.py)
  repocoder  top-3 masked chunks for "docstring + iteration-1 code"        (per generator and run, from the stored drafts)
  pca        PCA context block + clarification block                        (outputs/stage5, GPT track)
and measures how much of the reference solution's REPOSITORY DEPENDENCIES each prompt contains:
  deps = names the reference calls or accesses (foo(, .foo) that are defined somewhere in the repository index
         (def / class / top-level assignment), excluding the target's own name, builtins and dunders.
Writes outputs/diag/rootcause_e1.csv and prints the summary tables.
    python -I experiments/diag/rootcause_e1.py --benchmark <json> --index PCA_1.0/results/stage2
"""
import argparse, builtins, json, os, pickle, re, sys
import numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "experiments", "stage2")]
from stage2_resolve import Encoder, mask_for

H = os.path.join(ROOT, "outputs", "e1", "harness"); GENS = ("gpt41mini", "gpt41"); RUNS = (1, 2, 3)
METHODS = ("direct", "rag", "repocoder", "clarifygpt", "pca")
BUILTIN = set(dir(builtins)) | {"self", "cls", "None", "True", "False"}


def L(p):
    return {json.loads(l)["_id"]: any(g["is_pass"] for g in json.loads(l)["generate_results"]) for l in open(p, encoding="utf-8") if l.strip()}


def strip_doc(code):
    return re.sub(r'"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\'|#[^\n]*', "", code)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--benchmark", required=True); ap.add_argument("--index", required=True); a = ap.parse_args()
    ce = {r["_id"]: r for r in json.load(open(a.benchmark, encoding="utf-8"))["RECORDS"]}
    P = {p["sample_id"]: p for p in json.load(open(os.path.join(ROOT, "outputs", "stage5", "clarified_prompts.json"), encoding="utf-8")).values() if p["llm"] == "gpt"}
    sids = sorted(P)
    ref = L(os.path.join(ROOT, "outputs", "diag", "reference_all.jsonl_out.jsonl"))
    C = pickle.load(open(os.path.join(a.index, "repo_chunks.pkl"), "rb")); EM = pickle.load(open(os.path.join(a.index, "repo_embeddings.pkl"), "rb"))
    G = json.load(open(os.path.join(ROOT, "outputs", "e1", "codegen_e1.json"), encoding="utf-8"))
    CG = json.load(open(os.path.join(ROOT, "outputs", "e1", "clarifygpt.json"), encoding="utf-8"))
    OUT = {(g, m, r): L(os.path.join(H, f"{m}r{r}_{g}.jsonl_out.jsonl")) for g in GENS for m in METHODS for r in RUNS}
    defined = {}
    for repo, ch in C.items():
        s = set()
        for c in ch:
            s |= set(re.findall(r"(?:^|\n)\s*(?:async\s+)?def\s+(\w+)", c["chunk"])) | set(re.findall(r"(?:^|\n)\s*class\s+(\w+)", c["chunk"]))
            s |= set(re.findall(r"(?:^|\n)([A-Za-z_]\w*)\s*=", c["chunk"]))
        defined[repo] = s
    enc = Encoder(); masks = {s: (mask_for(ce[s], C[ce[s]["project"]]) if ce[s]["project"] in C else None) for s in sids}

    def topk(sid, vec):
        repo = ce[sid]["project"]
        if repo not in C:
            return []
        sims = np.where(masks[sid], -np.inf, EM[repo] @ vec)
        return [(C[repo][j]["file"], C[repo][j]["chunk"][:400], float(sims[j])) for j in np.argsort(sims)[-3:][::-1]]

    rag = dict(zip(sids, (topk(s, v) for s, v in zip(sids, enc([f"{ce[s]['name']} {ce[s]['docstring'][:1500]}" for s in sids])))))
    keys = [(g, s, r) for g in GENS for r in RUNS for s in sids]
    rc = dict(zip(keys, (topk(s, v) for (g, s, r), v in zip(keys, enc([f"{ce[s]['docstring'][:800]}\n{G[f'{g}::rag::{s}::r{r}']['code'][:1200]}" for g, s, r in keys])))))
    rows = []
    for s in sids:
        t = ce[s]; repo = t["project"]; body = strip_doc(t["code"])
        used = set(re.findall(r"\b([A-Za-z_]\w*)\s*\(", body)) | set(re.findall(r"\.([A-Za-z_]\w*)", body)) | set(re.findall(r"\b([A-Z][A-Z0-9_]{2,})\b", body))
        deps = {u for u in used if u in defined.get(repo, ()) and u != t["name"] and u not in BUILTIN and not u.startswith("__") and len(u) > 2}
        p = P[s]; pca_txt = p["context_block"] + p["clarif_block"]
        rag_txt = " ".join(c for _, c, _ in rag[s])
        cov = lambda txt: (sum(bool(re.search(r"\b" + re.escape(d) + r"\b", txt)) for d in deps) / len(deps)) if deps else np.nan
        row = dict(sid=s, repo=repo, level=t["level"], eligible=bool(ref.get(s)), n_deps=len(deps), deps=" ".join(sorted(deps)),
                   pca_has_ctx=bool(p["context_block"]), pca_has_qa=bool(p["clarif_block"]), pca_detected=int(p["n_detected"] or 0),
                   pca_ctx_chars=len(p["context_block"]), pca_qa_chars=len(p["clarif_block"]), rag_chars=len(rag_txt),
                   cov_doc=cov(t["docstring"]), cov_pca=cov(pca_txt), cov_pca_ctx=cov(p["context_block"]), cov_pca_qa=cov(p["clarif_block"]),
                   cov_rag=cov(rag_txt), cov_cg=cov(CG[s]["clarif_block"]),
                   cov_rc=np.nanmean([cov(" ".join(c for _, c, _ in rc[(g, s, r)])) for g in GENS for r in RUNS]) if deps else np.nan,
                   rag_top_sim=rag[s][0][2] if rag[s] else np.nan,
                   rag_same_file=sum(f == t["file_path"] or f.endswith("/" + t["file_path"]) or t["file_path"].endswith(f) for f, _, _ in rag[s]),
                   rag_test_file=sum(bool(re.search(r"(^|/)tests?/|test_|_test\.py|conftest", f)) for f, _, _ in rag[s]))
        for g in GENS:
            for m in METHODS:
                row[f"{g}_{m}"] = np.mean([OUT[(g, m, r)][s] for r in RUNS])
        rows.append(row)
    D = pd.DataFrame(rows); D.to_csv(os.path.join(ROOT, "outputs", "diag", "rootcause_e1.csv"), index=False)
    E = D[D.eligible]
    pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
    print(f"tasks {len(D)}, eligible {len(E)}; with >=1 repository dependency {int((E.n_deps > 0).sum())}")

    def pr(name, X):
        print(f"\n== {name} (n={len(X)}) ==")
        print(" ".join(f"{m}:{100 * X[[f'{g}_{m}' for g in GENS]].values.mean():5.1f}" for m in METHODS))
    pr("all eligible", E)
    for k, X in E.groupby(["pca_has_ctx", "pca_has_qa"]):
        pr(f"PCA gave context={k[0]}, Q&A={k[1]}", X)
    print("\n== share of the reference's repository dependencies present in the prompt (eligible tasks with deps) ==")
    X = E[E.n_deps > 0]
    print(X[["cov_doc", "cov_pca", "cov_pca_ctx", "cov_pca_qa", "cov_cg", "cov_rag", "cov_rc"]].mean().round(3).to_string())
    print("\nby PCA context present:"); print(X.groupby("pca_has_ctx")[["cov_pca", "cov_rag", "cov_rc"]].mean().round(3).to_string())
    print("\nprompt size (chars): PCA context", round(E.pca_ctx_chars[E.pca_has_ctx].mean()), "| PCA Q&A", round(E.pca_qa_chars[E.pca_has_qa].mean()),
          "| RAG", round(E.rag_chars.mean()))
    print("RAG top-3 from the target's own file (per task, mean)", round(E.rag_same_file.mean(), 2))
    for g in GENS:
        d = E[f"{g}_repocoder"] - E[f"{g}_pca"]
        print(f"\n[{g}] RepoCoder - PCA per task: RepoCoder better on {int((d > 0).sum())}, PCA better on {int((d < 0).sum())}")
    # does a higher dependency coverage go with passing? (pooled over methods with context)
    long = []
    for _, r in X.iterrows():
        for m, c in (("rag", "cov_rag"), ("repocoder", "cov_rc"), ("pca", "cov_pca")):
            long.append(dict(cov=r[c], ok=np.mean([r[f"{g}_{m}"] for g in GENS]), m=m))
    Lg = pd.DataFrame(long); Lg["bin"] = pd.cut(Lg["cov"], [-0.01, 0, 0.5, 1.0], labels=["none", "some", "most/all"])
    print("\npass rate by dependency coverage (all three context methods pooled):")
    print((100 * Lg.groupby("bin", observed=True).ok.agg(["mean", "count"])).round(1).to_string())


if __name__ == "__main__":
    main()
