"""Agreement of the three v3.2 chat annotators on one rest batch (or all imported rest batches).
Usage: python batch_agreement.py --batch 2   |   --batch all"""
import argparse, itertools, json, os
import numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--batch", default="all"); a = ap.parse_args()
D = "experiments/stage1_relabel/"; O = "outputs/stage1_relabel_v3_2/raw/"
A = {"opus": "manual_claude-opus-5.5-chat", "gemini": "manual_gemini-chat-high-thinking", "gpt-T": "manual_chatgpt-thinking-chat"}
T = ["func", "param", "dep", "ctx"]
m = pd.read_csv(D + "claude_chat/rest_item_map.csv")
if a.batch != "all": m = m[m.batch == int(a.batch)]
L = {k: {r["prompt_id"]: r["labels"] for r in map(json.loads, open(O + f + ".jsonl", encoding="utf-8"))} for k, f in A.items()}
m = m[m.prompt_id.apply(lambda i: all(i in L[k] for k in A))]
ids = list(m.prompt_id); src = dict(zip(m.prompt_id, m.source))
def fleiss(M):
    n = M.shape[1]; p1 = M.sum(1); P = ((p1*(p1-1)+(n-p1)*(n-p1-1))/(n*(n-1))).mean(); pj = M.mean(); Pe = pj**2+(1-pj)**2
    return (P-Pe)/(1-Pe) if Pe < 1 else float("nan")
def cohen(x, y):
    po = (x == y).mean(); pe = x.mean()*y.mean()+(1-x.mean())*(1-y.mean()); return (po-pe)/(1-pe) if pe < 1 else float("nan")
print(f"rest batch {a.batch}: {len(ids)} prompts labelled by all three")
for scope, sel in [("all", ids), ("coderEval", [i for i in ids if src[i] == "coderEval"]), ("swe-bench", [i for i in ids if src[i] == "swe-bench"])]:
    if not sel: continue
    Ms = {t: np.array([[L[k][i][t] for k in A] for i in sel]) for t in T}
    fk = {t: fleiss(Ms[t]) for t in T}
    print(f"\n[{scope}, {len(sel)}] Fleiss " + "  ".join(f"{t} {fk[t]:.2f}" for t in T) + f" | mean {np.nanmean(list(fk.values())):.2f}")
    print("  pos rate opus/gemini/gpt-T: " + "  ".join(f"{t} {Ms[t].mean(0).round(2).tolist()}" for t in T))
    print("  majority pos: " + "  ".join(f"{t} {(Ms[t].sum(1) >= 2).mean():.2f}" for t in T))
    if scope == "all":
        for x, y in itertools.combinations(A, 2):
            ks = [cohen(Ms[t][:, list(A).index(x)], Ms[t][:, list(A).index(y)]) for t in T]
            print(f"  Cohen {x}-{y}: " + " ".join(f"{t} {k:.2f}" for t, k in zip(T, ks)) + f" | mean {np.nanmean(ks):.2f}")
        tie = sum((Ms[t][:, 0] != Ms[t][:, 2]).sum() for t in T)
        print(f"  Opus and GPT-T disagree (Gemini breaks tie): {tie}/{4*len(sel)} labels ({tie/(4*len(sel)):.0%})")
