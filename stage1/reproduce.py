"""One command to reproduce every Stage 1 result in the paper:
    python stage1/reproduce.py
Downloads the checkpoint if needed, then runs 00 -> 04 -> 05 -> 06 -> 07.
Results and figures go to outputs/stage1/; the final line says ALL MATCH or SOME VALUES DIFFER.
About 5 minutes on a GPU, roughly 20-30 minutes on a laptop CPU."""
import subprocess, sys, time
from common import ROOT
from download_checkpoint import ensure_checkpoint

STEPS = [
    ("00_check_inputs.py", "check inputs (data, checkpoint SHA-256, label counts, split)"),
    ("04_evaluate.py", "detector: thresholds, Table 5 metrics, Figs. 3-5"),
    ("05_influence_matrix.py", "influence matrix I(t -> t')"),
    ("06_run_pipeline.py", "ranking, top-k, cascade, alpha/beta sweep, Fig. 6"),
    ("07_verify.py", "compare every number with the paper"),
]

ensure_checkpoint()
t0 = time.time()
for script, what in STEPS:
    print(f"\n{'=' * 78}\n>>> {script}: {what}\n{'=' * 78}", flush=True)
    rc = subprocess.call([sys.executable, str(ROOT / "stage1" / script)])
    if rc != 0:
        sys.exit(f"\n{script} exited with code {rc}. See the output above.")
print(f"\nStage 1 reproduced in {(time.time() - t0) / 60:.1f} min. Outputs: outputs/stage1/")
