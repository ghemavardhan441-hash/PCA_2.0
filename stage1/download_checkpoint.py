"""Download the released detector checkpoint (499 MB) to checkpoints/pca_ambiguity_detector.pt
and verify its SHA-256. Does nothing if a verified copy is already there.
Usage: python stage1/download_checkpoint.py [--url URL]"""
import argparse, os, sys, urllib.request
from common import CHECKPOINT, CHECKPOINT_SHA256, CHECKPOINT_SIZE, CHECKPOINT_URL, sha256


def ensure_checkpoint(url=CHECKPOINT_URL):
    if os.path.exists(CHECKPOINT) and os.path.getsize(CHECKPOINT) == CHECKPOINT_SIZE:
        if sha256(CHECKPOINT) == CHECKPOINT_SHA256:
            print(f"Checkpoint already present and verified: {CHECKPOINT}")
            return
        print("Existing checkpoint has the wrong SHA-256; downloading again.")
    os.makedirs(os.path.dirname(CHECKPOINT), exist_ok=True)
    tmp = CHECKPOINT + ".part"
    print(f"Downloading {url}\n  -> {CHECKPOINT} ({CHECKPOINT_SIZE / 1e6:.0f} MB)")

    def progress(blocks, bsize, total):
        done = min(blocks * bsize, total if total > 0 else CHECKPOINT_SIZE)
        print(f"\r  {done / 1e6:7.1f} / {CHECKPOINT_SIZE / 1e6:.1f} MB", end="", flush=True)

    urllib.request.urlretrieve(url, tmp, reporthook=progress)
    print()
    got = sha256(tmp)
    if got != CHECKPOINT_SHA256:
        os.remove(tmp)
        sys.exit(f"SHA-256 mismatch after download (got {got}). The file was deleted; please retry.")
    os.replace(tmp, CHECKPOINT)
    print("Checkpoint downloaded and verified.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=CHECKPOINT_URL)
    ensure_checkpoint(ap.parse_args().url)
