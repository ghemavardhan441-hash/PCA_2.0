"""PCA v2 helpers: repository symbol tables from the harness snapshot, a grounding check for clarification answers,
and import lines for evidence snippets.

Symbols are collected from every source file of the task's repository snapshot, with the TARGET FUNCTION's own body removed
(so nothing defined only inside the hidden target can count as grounded). Private (double-underscore) attributes are checked
against the target's enclosing class only, because Python mangles them per class.
"""
import ast, builtins, keyword, os, re, sys, warnings
warnings.filterwarnings("ignore", category=SyntaxWarning)
from functools import lru_cache

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SNAP = os.path.join(ROOT, "data", "repo_snapshot")
STDLIB = set(sys.stdlib_module_names)
BUILTIN_NAMES = set(dir(builtins)) | set(keyword.kwlist)
for _t in (dict, list, str, set, tuple, bytes, int, float, object, type):
    BUILTIN_NAMES |= set(dir(_t))


def repo_dir(project):
    return os.path.join(SNAP, project.replace("/", "---"))


def find_file(project, file_path):
    """Snapshot path of a repository file (the benchmark's file_path may be relative to a sub-directory)."""
    rd = repo_dir(project); fp = file_path.replace("\\", "/")
    for cand in (os.path.join(rd, fp), os.path.join(rd, "src", fp)):
        if os.path.exists(cand):
            return cand
    for root, _, files in os.walk(rd):
        for f in files:
            p = os.path.join(root, f).replace("\\", "/")
            if p.endswith("/" + fp) or fp.endswith(os.path.relpath(p, rd).replace("\\", "/")):
                return p
    return None


def _names_in(tree, skip=None):
    """Identifiers defined in a module: defs, classes, assignment targets, attributes set on self, imports, parameters."""
    out = set()
    for n in ast.walk(tree):
        if skip is not None and n is skip:
            continue
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(n.name)
            if not isinstance(n, ast.ClassDef):
                out |= {a.arg for a in n.args.args + n.args.kwonlyargs}
        elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            out.add(n.id)
        elif isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store):
            out.add(n.attr)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for al in n.names:
                out |= set((al.asname or al.name).split("."))
            if isinstance(n, ast.ImportFrom) and n.module:
                out |= set(n.module.split("."))
    return out


def _strip_target(tree, name):
    """Return (tree, target_node, enclosing_class) with the target function located (not removed)."""
    target, klass = None, None
    for n in ast.walk(tree):
        if isinstance(n, ast.ClassDef):
            for b in n.body:
                if isinstance(b, (ast.FunctionDef, ast.AsyncFunctionDef)) and b.name == name:
                    target, klass = b, n
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name and target is None:
            target = n
    return target, klass


@lru_cache(maxsize=None)
def _repo_symbols_base(project):
    """Symbols of every file in the repository (target not removed yet) + module/package names, per file."""
    rd = repo_dir(project); per_file = {}
    for root, _, files in os.walk(rd):
        for f in files:
            if not f.endswith(".py"):
                continue
            p = os.path.join(root, f)
            try:
                per_file[p] = _names_in(ast.parse(open(p, encoding="utf-8", errors="ignore").read()))
            except SyntaxError:
                per_file[p] = set()
            rel = os.path.relpath(p, rd).replace("\\", "/")[:-3].split("/")
            per_file[p] |= set(rel)
    return per_file


@lru_cache(maxsize=None)
def task_symbols(project, file_path, name):
    """(repo symbols without the target body, private attributes of the enclosing class without the target body)."""
    per_file = _repo_symbols_base(project); tf = find_file(project, file_path)
    syms = set()
    for p, s in per_file.items():
        if tf is None or os.path.normcase(p) != os.path.normcase(tf):
            syms |= s
    cls_priv = set()
    if tf:
        tree = ast.parse(open(tf, encoding="utf-8", errors="ignore").read())
        target, klass = _strip_target(tree, name)
        syms |= _names_in(tree, skip=target) - ({name} if target is None else set())
        syms.add(name)
        if klass is not None:
            for b in klass.body:
                if b is target:
                    continue
                for n in ast.walk(b):
                    if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store):
                        cls_priv.add(n.attr)
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        cls_priv.add(n.name)
    return syms, cls_priv


@lru_cache(maxsize=None)
def file_symbols(project, file_path, name):
    """Names defined in or imported into the target's own file, target body excluded."""
    tf = find_file(project, file_path)
    if not tf:
        return set()
    tree = ast.parse(open(tf, encoding="utf-8", errors="ignore").read())
    target, _ = _strip_target(tree, name)
    return _names_in(tree, skip=target)


CODE_SPAN = re.compile(r"`([^`]+)`")
SELF_ATTR = re.compile(r"\bself\.(\w+)")
DOTTED = re.compile(r"(?<![\w.])([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+)(?![\w(])")
PATHLIKE = re.compile(r"([\w./-]+)\.py\b")
NAME_SPAN = re.compile(r"^\s*([A-Za-z_][\w.]*)\s*(\(\s*\))?\s*$")
ALIASES = {"np", "pd", "plt", "tf", "torch", "sp", "nx"}
_STD_MEMBERS = set()
for _m in ("argparse", "xml.etree.ElementTree", "configparser", "tempfile", "glob", "hashlib", "base64", "uuid", "collections", "typing", "re", "os", "os.path", "functools", "itertools", "datetime", "pathlib", "json", "abc", "enum",
           "dataclasses", "logging", "subprocess", "shutil", "io", "copy", "math", "time", "threading", "zipfile", "inspect", "string"):
    try:
        _mod = __import__(_m, fromlist=["_"]); _STD_MEMBERS |= set(dir(_mod))
        for _a in dir(_mod):
            if isinstance(getattr(_mod, _a, None), type):
                _STD_MEMBERS |= set(dir(getattr(_mod, _a)))
    except Exception:
        pass


def ungrounded(answer, seen_text, project, file_path, name):
    """Code-like names in an answer that do not exist in the repository snapshot / were not shown to the answerer.
    Checked: self.<attr> (private __attr only against the enclosing class), single names or dotted paths written in
    backticks, dotted paths in prose, and .py file paths. Expressions inside backticks are not checked."""
    syms, cls_priv = task_symbols(project, file_path, name)
    fsyms = file_symbols(project, file_path, name)
    seen = set(re.findall(r"[A-Za-z_]\w*", seen_text))
    ok = lambda p: p in seen or p in syms or p in BUILTIN_NAMES or p in STDLIB or p in _STD_MEMBERS or p in ALIASES
    bad = []
    for attr in SELF_ATTR.findall(answer):
        if attr.startswith("__") and not attr.endswith("__"):
            if attr not in cls_priv and attr not in seen:
                bad.append(f"self.{attr}")
        elif not ok(attr):
            bad.append(f"self.{attr}")
    text = PATHLIKE.sub(" ", answer)
    names = set()
    for span in CODE_SPAN.findall(text):
        m = NAME_SPAN.match(span)
        if m:
            names.add(m.group(1))
    names |= set(DOTTED.findall(re.sub(r"`[^`]*`", " ", text)))
    for c in names:
        parts = [x for x in c.split(".") if x]
        if not parts or c.startswith("self.") or parts[0] in STDLIB or c.lower() in ("e.g", "i.e", "etc", "vs"):
            continue
        if any(not ok(x) for x in parts):
            bad.append(c)
        elif len(parts) == 1 and parts[0].startswith("_") and not parts[0].startswith("__") and parts[0] not in fsyms and parts[0] not in seen:
            bad.append(c)  # a private helper must be defined in, or imported into, the target's own file
    for pth in PATHLIKE.findall(answer):
        parts = [x for x in re.split(r"[/.]", pth) if x]
        if parts and not all(ok(x) for x in parts):
            bad.append(pth + ".py")
    return sorted(set(bad))


@lru_cache(maxsize=None)
def import_lines(project, rel_file, limit=8):
    """Top-level import statements of a repository file in the snapshot (to show with an evidence snippet)."""
    p = os.path.join(repo_dir(project), rel_file)
    if not os.path.exists(p):
        return []
    try:
        tree = ast.parse(open(p, encoding="utf-8", errors="ignore").read())
    except SyntaxError:
        return []
    src = open(p, encoding="utf-8", errors="ignore").read().split("\n"); out = []
    for n in tree.body:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            out.append(" ".join(l.strip() for l in src[n.lineno - 1:n.end_lineno]))
    return out[:limit]
