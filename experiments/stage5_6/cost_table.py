"""Cost/latency table from the API call logs (llm_calls.jsonl). python -I experiments/stage5_6/cost_table.py [log ...]"""
import json, os, sys
from collections import defaultdict
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
logs = sys.argv[1:] or [os.path.join(ROOT, "llm_calls.jsonl")]
S = defaultdict(lambda: dict(n=0, ok=0, pt=[], ct=[], lat=[], models=set()))
bad = 0
for lg in logs:
    for line in open(lg, encoding="utf-8", errors="replace"):
        try:
            j = json.loads(line)
        except Exception:
            bad += 1; continue
        st = j.get("stage") or "?"
        if st == "keycheck":
            continue
        name = {"stage3_question": "Stage 3: question generation", "stage3_ground_truth_question": "Stage 3: reference questions (evaluation only)",
                "stage4_dev_answer": "Stage 4: developer-simulated answers", "stage4_oracle_answer": "Stage 4: oracle answers (upper bound only)"}.get(st)
        if st == "stage6":
            m = (j.get("meta") or {}).get("condition") if isinstance(j.get("meta"), dict) else None
            name = f"Stage 6: code generation ({j.get('track') or j.get('requested_model')})"
        name = name or st
        s = S[name]; s["n"] += 1; s["models"].add(j.get("returned_model") or j.get("requested_model"))
        if not j.get("error"):
            s["ok"] += 1; s["pt"].append(j.get("prompt_tokens") or 0); s["ct"].append(j.get("completion_tokens") or 0); s["lat"].append(j.get("latency_s") or 0)
L = ["# API usage per stage (from llm_calls.jsonl)", "", f"Unparseable log lines skipped: {bad}", "",
     "| Step | Model(s) | Successful calls | Mean prompt tokens | Mean completion tokens | Median latency (s) |", "|---|---|---|---|---|---|"]
for k in sorted(S):
    s = S[k]
    if not s["ok"]:
        continue
    L.append(f"| {k} | {', '.join(sorted(str(m) for m in s['models']))} | {s['ok']} | {np.mean(s['pt']):.0f} | {np.mean(s['ct']):.0f} | {np.median(s['lat']):.2f} |")
out = os.path.join(ROOT, "verified_runs", "final_stage6", "cost_table.md")
open(out, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n"); sys.stdout.reconfigure(encoding="utf-8"); print("\n".join(L))
