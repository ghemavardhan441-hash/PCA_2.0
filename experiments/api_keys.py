"""Load API keys without ever printing them.
Order: existing environment variables, then the private file %USERPROFILE%\\.pca_keys.env (KEY=value lines; outside the
repository, never committed), then a hidden prompt."""
import getpass, os

KEY_FILE = os.path.join(os.path.expanduser("~"), ".pca_keys.env")


def load_keys(needed=("OPENAI_API_KEY",)):
    if os.path.exists(KEY_FILE):
        for line in open(KEY_FILE, encoding="utf-8-sig"):
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1); k, v = k.strip(), v.strip().strip('"').strip("'")
            if v and not v.startswith("paste-") and not os.environ.get(k):
                os.environ[k] = v
    for k in needed:
        if not os.environ.get(k):
            os.environ[k] = getpass.getpass(f"{k} (input hidden): ").strip()
        print(f"{k}: loaded ({len(os.environ[k])} characters)")
