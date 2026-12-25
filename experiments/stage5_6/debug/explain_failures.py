"""Run inside the codereval container: for each {"_id", "code", "tag"} line of a jsonl, splice the code into the
task's test file exactly like PythonExec.py and print the tail of the test output.
    python3 explain_failures.py cases.jsonl
"""
import json, os, subprocess, sys, ast
P = "/home/travis/builds/repos/"
STD = {"/home/travis/builds/repos/standalone/neo4j-_meta-deprecated.py": P + "neo4j---neo4j-python-driver/src/neo4j/_meta_deprecated_passk_validte.py",
       "/home/travis/builds/repos/standalone/neo4j-work-query-unit_of_work.py": P + "neo4j---neo4j-python-driver/src/neo4j/_work/query_unit_of_work_passk_validte.py",
       "/home/travis/builds/repos/standalone/krake-krake-controller-kubernetes-hooks-on.py": P + "rak-n-rok---Krake/krake/krake/controller/kubernetes/hooks_on_passk_validte.py"}
C = {r["_id"]: r for r in json.load(open("/home/travis/builds/CoderEval4Python.json", encoding="utf-8"))["RECORDS"]}


def test_file(d):
    s = P + "standalone/" + d["file_path"].replace(".py", "").replace("/", "-") + "-" + d["name"] + ".py"
    if s in STD: return STD[s]
    if os.path.exists(s): return s
    proj = P + d["project"].replace("/", "---")
    base = proj + "/src" if proj.endswith("neo4j---neo4j-python-driver") else proj
    return os.path.join(base, d["file_path"]).replace(".py", "_" + d["name"] + "_passk_validte.py")


for line in open(sys.argv[1], encoding="utf-8"):
    q = json.loads(line); d = C[q["_id"]]; f = test_file(d); src = open(f).read(); L = src.split("\n"); new = None
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.FunctionDef) and n.name in (d["name"], "_" + d["name"]):
            ind = len(L[n.lineno - 1]) - len(L[n.lineno - 1].lstrip(" "))
            new = "\n".join(L[:n.lineno - 1]) + "\n<INS>\n" + "\n".join(L[n.end_lineno:]) + "\n"; ind0 = ind
    code = q["code"]; ci = len(code.split("\n")[0]) - len(code.split("\n")[0].lstrip(" "))
    if ind0 > ci: code = "\n".join(" " * (ind0 - ci) + c for c in code.split("\n"))
    tmp = f.replace(".py", "_dbg.py"); open(tmp, "w").write(new.replace("<INS>", code))
    try:
        p = subprocess.run([sys.executable, tmp], capture_output=True, text=True, timeout=30); out = (p.stdout + p.stderr).strip().split("\n")
        rc = p.returncode
    except subprocess.TimeoutExpired:
        out, rc = ["TIMEOUT"], "timeout"
    os.remove(tmp)
    print(f"##### {q['tag']} | {d['name']} | {d['level']} | rc={rc} | inside class: {ind0 > 0}")
    print("\n".join(out[-6:])[:900])
