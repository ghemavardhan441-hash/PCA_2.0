"""Run the CoderEval Docker harness (PythonExec.py, n = 1) on every outputs/stage6/harness/*.jsonl file.
One container per condition (PythonExec edits repository files in place, so files never share a container).
    python -I experiments/stage5_6/run_harness.py [--image codereval]
Writes outputs/stage6/harness/<file>_out.jsonl.
"""
import argparse, glob, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
HZ = os.path.join(ROOT, "outputs", "stage6", "harness")
WD = "/home/travis/builds"


def sh(args, **kw):
    env = dict(os.environ, MSYS_NO_PATHCONV="1")
    return subprocess.run(args, capture_output=True, text=True, env=env, **kw)


def run_condition(cond, files, image):
    name = f"pca_h_{cond}"
    sh(["docker", "rm", "-f", name])
    r = sh(["docker", "run", "-d", "--name", name, image, "sleep", "infinity"])
    if r.returncode:
        return f"{cond}: could not start container: {r.stderr[:200]}"
    out = []
    for f in files:
        base = os.path.basename(f); t0 = time.time()
        sh(["docker", "cp", f, f"{name}:{WD}/{base}"])
        r = sh(["docker", "exec", "-w", WD, name, "bash", "-lc", f"timeout 5400 python3 PythonExec.py {base} 1 > {base}.log 2>&1"])
        r2 = sh(["docker", "cp", f"{name}:{WD}/{base}_out.jsonl", f + "_out.jsonl"])
        n = sum(1 for _ in open(f + "_out.jsonl", encoding="utf-8")) if os.path.exists(f + "_out.jsonl") else 0
        out.append(f"{base}: {n} results in {time.time() - t0:.0f}s" + ("" if r2.returncode == 0 else " (copy failed)"))
        print(out[-1], flush=True)
    sh(["docker", "rm", "-f", name])
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--image", default="codereval"); ap.add_argument("--only-missing", action="store_true")
    ap.add_argument("--dir", default=HZ, help="folder of harness .jsonl files (PCA v2: outputs/v2/stage6/harness)"); a = ap.parse_args()
    files = sorted(f for f in glob.glob(os.path.join(a.dir, "*.jsonl")) if not f.endswith("_out.jsonl"))
    if a.only_missing:
        files = [f for f in files if not os.path.exists(f + "_out.jsonl")]
    by = {}
    for f in files:
        by.setdefault(os.path.basename(f).split("_")[0] if not os.path.basename(f).startswith(("ctx_only", "qa_only"))
                      else "_".join(os.path.basename(f).split("_")[:2]), []).append(f)
    print({k: [os.path.basename(x) for x in v] for k, v in by.items()}, flush=True)
    with ThreadPoolExecutor(len(by)) as ex:
        for res in ex.map(lambda kv: run_condition(kv[0], kv[1], a.image), by.items()):
            pass
    print("harness done")


if __name__ == "__main__":
    main()
