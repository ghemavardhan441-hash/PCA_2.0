"""Store or replace one API key in the private key file (%USERPROFILE%\\.pca_keys.env), typed hidden.

    python -I experiments/set_key.py GEMINI_API_KEY

The previous value, if any, is kept in the same file as <NAME>_PREVIOUS so nothing is lost. The key is never printed.
"""
import getpass, os, sys

KEY_FILE = os.path.join(os.path.expanduser("~"), ".pca_keys.env")
name = sys.argv[1] if len(sys.argv) > 1 else "GEMINI_API_KEY"
val = getpass.getpass(f"Paste {name} and press Enter (input hidden): ").strip()
if not val:
    sys.exit("Nothing entered; file unchanged.")
lines = open(KEY_FILE, encoding="utf-8").read().splitlines() if os.path.exists(KEY_FILE) else []
out = []
for ln in lines:
    if ln.startswith(f"{name}="):
        out = [x for x in out if not x.startswith(f"{name}_PREVIOUS=")]
        out.append(f"{name}_PREVIOUS={ln.split('=', 1)[1]}")
    elif not ln.startswith(f"{name}_PREVIOUS=") or not any(l.startswith(f"{name}=") for l in lines):
        out.append(ln)
out.append(f"{name}={val}")
open(KEY_FILE, "w", encoding="utf-8").write("\n".join(out) + "\n")
print(f"Saved {name} ({len(val)} characters) to {KEY_FILE}. You can close this tab.")
