"""PCA v3: target-file skeleton for repository context localization.

The skeleton of the file that will contain the target function, built from the harness snapshot with the target removed:
  * the file's import statements and module-level constants (single-line assignments);
  * for a method: its class header, class-level assignments, the body of __init__ (attribute set-up) unless __init__ is the
    target, and the signature + first docstring line of every other method;
  * for a module-level function: the signature + first docstring line of every other top-level function and class.
No function body other than __init__ is shown, and nothing from the target function. A leak check rejects any skeleton
that shares >= 3 significant lines with the reference implementation.
"""
import ast, os, re, sys, warnings
from functools import lru_cache
warnings.filterwarnings("ignore", category=SyntaxWarning)
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "experiments", "v2"), os.path.join(ROOT, "experiments", "stage2")]
from grounding import find_file
from stage2_resolve import sig_lines

MAX_CHARS = 2000


def _header(src_lines, fn):
    end = fn.body[0].lineno - 1
    head = " ".join(l.strip() for l in src_lines[fn.lineno - 1:end]) or src_lines[fn.lineno - 1].strip()
    doc = ast.get_docstring(fn)
    first = doc.strip().split("\n")[0][:120] if doc else ""
    return head, first


def _target(tree, name):
    for n in ast.walk(tree):
        if isinstance(n, ast.ClassDef):
            for b in n.body:
                if isinstance(b, (ast.FunctionDef, ast.AsyncFunctionDef)) and b.name == name:
                    return b, n
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name:
            return n, None
    return None, None


@lru_cache(maxsize=None)
def build_skeleton(project, file_path, name, ref_code=""):
    tf = find_file(project, file_path)
    if not tf:
        return ""
    src = open(tf, encoding="utf-8", errors="ignore").read(); L = src.split("\n")
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return ""
    target, klass = _target(tree, name)
    out = []
    imps = [" ".join(l.strip().rstrip("\\").strip() for l in L[n.lineno - 1:n.end_lineno]) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    consts = [L[n.lineno - 1].strip() for n in tree.body if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.lineno == n.end_lineno
              and len(L[n.lineno - 1]) < 120]
    out += imps[:15] + consts[:10]
    if klass is not None:
        bases = ", ".join(ast.unparse(b) for b in klass.bases)
        out.append(f"class {klass.name}({bases}):" if bases else f"class {klass.name}:")
        for b in klass.body:
            if b is target:
                out.append(f"    # <target method `{name}` goes here>")
            elif isinstance(b, (ast.Assign, ast.AnnAssign)) and b.lineno == b.end_lineno:
                out.append("    " + L[b.lineno - 1].strip())
            elif isinstance(b, (ast.FunctionDef, ast.AsyncFunctionDef)):
                h, d = _header(L, b)
                out.append("    " + h + (f"  # {d}" if d else ""))
                if b.name == "__init__":
                    body = [l for l in L[b.body[0].lineno - 1:b.end_lineno] if l.strip() and not l.strip().startswith(('"""', "'''"))]
                    out += ["        " + l.strip() for l in body[:15]]
    else:
        for n in tree.body:
            if n is target:
                out.append(f"# <target function `{name}` goes here>")
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                h, d = _header(L, n); out.append(h + (f"  # {d}" if d else ""))
            elif isinstance(n, ast.ClassDef):
                bases = ", ".join(ast.unparse(b) for b in n.bases); doc = ast.get_docstring(n)
                out.append((f"class {n.name}({bases}):" if bases else f"class {n.name}:") + (f"  # {doc.strip().split(chr(10))[0][:100]}" if doc else ""))
    sk = []; n = 0
    for l in out:
        if n + len(l) + 1 > MAX_CHARS:
            break
        sk.append(l); n += len(l) + 1
    sk = "\n".join(sk)
    if ref_code:
        tl = sig_lines(ref_code)
        if tl and len(tl & sig_lines(sk)) >= min(3, len(tl)):
            return ""  # would reveal the target
    return sk


def skeleton_block(sk, file_path):
    if not sk:
        return ""
    return f"\n# FILE CONTEXT ({file_path}, target removed):\n" + "".join(f"#   {l}\n" for l in sk.split("\n"))
