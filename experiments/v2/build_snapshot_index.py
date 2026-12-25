"""PCA v2, fix B: repository index built from the exact repository snapshot the CoderEval Docker harness tests against.

Source files only (copied out of the `codereval` image by excluding test directories, test_*.py / *_test.py, conftest.py,
docs/build dirs and every CoderEval *_passk_validte* file). Chunking (512 chars, 64 overlap, files > 50 KB skipped) and the
encoder (UniXcoder, mean pooling, L2-normalised) are unchanged from the submitted pipeline.
    python -I experiments/v2/build_snapshot_index.py --snapshot data/repo_snapshot --out outputs/v2/index
"""
import argparse, os, pickle, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "experiments", "stage2"))
CHUNK_SIZE, CHUNK_OVERLAP = 512, 64


def chunk_code(text):  # identical to PCA_1.0/stage2_context_resolution.py
    chunks, cur, n = [], [], 0
    for line in text.split("\n"):
        cur.append(line); n += len(line) + 1
        if n >= CHUNK_SIZE:
            chunks.append("\n".join(cur)); ov, ol = [], 0
            for l in reversed(cur):
                if ol + len(l) > CHUNK_OVERLAP:
                    break
                ov.insert(0, l); ol += len(l) + 1
            cur, n = ov, ol
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--snapshot", default=os.path.join(ROOT, "data", "repo_snapshot"))
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "v2", "index")); ap.add_argument("--count-only", action="store_true")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    C = {}
    for d in sorted(os.listdir(a.snapshot)):
        rp = os.path.join(a.snapshot, d); repo = d.replace("---", "/"); lst = []
        for root, dirs, files in os.walk(rp):
            dirs[:] = sorted(x for x in dirs if not x.startswith(".") and x != "__pycache__")
            for f in sorted(files):
                p = os.path.join(root, f)
                if not f.endswith(".py") or os.path.getsize(p) > 50000:
                    continue
                txt = open(p, encoding="utf-8", errors="ignore").read()
                if len(txt.strip()) < 20:
                    continue
                rel = os.path.relpath(p, rp).replace("\\", "/")
                lst += [{"file": rel, "chunk": c, "chunk_idx": i} for i, c in enumerate(chunk_code(txt))]
        C[repo] = lst
    print(f"{len(C)} repos, {sum(map(len, C.values()))} chunks", flush=True)
    if a.count_only:
        return
    from stage2_resolve import Encoder
    enc = Encoder(); E = {}; t0 = time.time()
    for i, (repo, lst) in enumerate(C.items()):
        E[repo] = enc([c["chunk"] for c in lst], bs=32) if lst else np.zeros((0, 768), np.float32)
        print(f"  [{i + 1}/{len(C)}] {repo}: {len(lst)} chunks ({time.time() - t0:.0f}s)", flush=True)
    pickle.dump(C, open(os.path.join(a.out, "repo_chunks.pkl"), "wb")); pickle.dump(E, open(os.path.join(a.out, "repo_embeddings.pkl"), "wb"))
    print("index written to", a.out)


if __name__ == "__main__":
    main()
