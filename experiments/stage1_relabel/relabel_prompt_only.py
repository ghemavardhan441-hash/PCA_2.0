"""Pilot: relabel the Stage 1 benchmark prompts from the PROMPT ONLY, with several LLMs.

Why: the released labels were produced by gpt-4o-mini looking at the prompt *plus* one model's
CoT steps, generated code and failure analysis, while the detector only sees the prompt. Copies
of the same prompt therefore carry different labels (181 of 255 repeated prompts disagree).
Here every annotator sees exactly what the detector sees, using the same four-type taxonomy.

What it does
  1. Takes the unique non-empty prompts of data/annotations_LABELED.xlsx (one per prompt text).
  2. Asks each annotator LLM (default: three model families) for the four 0/1 labels,
     temperature 0, JSON output. Calls are cached, so a rerun resumes where it stopped.
     A failed call is recorded as missing, never silently turned into zeros.
  3. Majority vote per type, agreement statistics (pairwise Cohen's kappa, Fleiss' kappa,
     unanimity), comparison with the released labels.
  4. Writes a blank, blinded spreadsheet of 100 random prompts for two human annotators.

Keys come from environment variables only (OPENAI_API_KEY, GEMINI_API_KEY, SARVAM_API_KEY, ...).
DeepSeek V4.1 Flash is reached through Sarvam (api.sarvam.ai/v2) with thinking off.

Usage
  python experiments/stage1_relabel/relabel_prompt_only.py --limit 10      # small paid test
  python experiments/stage1_relabel/relabel_prompt_only.py                  # all prompts
  python experiments/stage1_relabel/relabel_prompt_only.py --fake           # offline test, no API
  --annotators openai:gpt-4.1-mini gemini:gemini-2.5-flash sarvam:deepseekv4.1-flash-1214
"""
import argparse, hashlib, json, os, random, re, sys, time
from itertools import combinations
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "PCA_1.0")); sys.path.insert(0, os.path.join(ROOT, "stage1"))
os.chdir(ROOT)
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ANNOTATIONS = "data/annotations_LABELED.xlsx"
OUT = "outputs/stage1_relabel"
KEYS = ["func", "param", "dep", "ctx"]
OLD = ["func_label", "param_label", "dep_label", "ctx_label"]
TYPES = ["Functional", "Parametric", "Dependency", "Contextual"]
DEFAULT_ANNOTATORS = ["openai:gpt-4.1-mini", "gemini:gemini-2.5-flash", "sarvam:deepseekv4.1-flash-1214"]

# Same taxonomy text as the original annotation (PCA_1.0/stage1_ambiguity_detector.py), with the
# one change this pilot is about: the annotator is given the prompt and nothing else.
SYSTEM_PROMPT = """You are an expert code-generation researcher. You are annotating code generation prompts for ambiguity types based on the taxonomy from Zhang et al. (2026).

Given ONLY a code generation prompt (no code, no reasoning steps, no repository), classify whether EACH of the following 4 ambiguity types is present in the PROMPT:

1. **Functional Ambiguity (func)**: The intended behavior is underspecified. "What exactly should the function do?" is open to more than one valid interpretation. Examples: recursive vs. single-pass removal, ascending vs. descending sort, whether to handle edge cases.

2. **Parametric Ambiguity (param)**: Input parameter semantics are undefined or unclear. The parameters are named but their meaning, format, type, or valid range is not specified. Examples: a 'threshold' argument — is it a percentage, count, or similarity score? A 'key' — string or int?

3. **Dependency Ambiguity (dep)**: Required external functions, modules, classes, or utilities are not named or imported. The prompt assumes the existence of helpers without specifying which ones. Examples: "Validate the input" without naming validate_schema(), using Structure() without import.

4. **Contextual Ambiguity (ctx)**: The prompt assumes repository-level knowledge that is not provided. It assumes "you already know how we do things here." Examples: "Follow our standard error format" with no spec, assuming knowledge of project-specific classes, data structures, or configurations.

IMPORTANT RULES:
- Judge ambiguity ONLY from the prompt text. If the prompt itself is unclear/underspecified for that category, label it 1.
- A prompt can have MULTIPLE ambiguity types simultaneously (multi-label).
- A prompt can also have ZERO ambiguity types if it is fully clear and self-contained.
- Be strict: only mark 1 if there is genuine ambiguity, not just brevity.

Respond ONLY with a JSON object (no markdown, no explanation):
{"func": 0 or 1, "param": 0 or 1, "dep": 0 or 1, "ctx": 0 or 1}"""

# v2 ("tightened") definitions: the same four types, each turned into an explicit test with a
# clear boundary between neighbouring types. Written after the v1 pilot showed (a) Functional
# marked for almost any short prompt, (b) Dependency and Contextual overlapping whenever a project
# class is named, (c) issue reports labelled inconsistently. The examples are invented, not taken
# from the benchmark, so they cannot leak into the calibration set.
SYSTEM_PROMPT_V2 = """You are annotating code-generation prompts for four types of ambiguity. You see ONLY the prompt text: no code, no function signature, no repository.

Decide each type on its own by applying its test. Mark 1 only when the test is clearly met; when in doubt, mark 0. Shortness alone is never ambiguity.

1. Functional (func): WHAT the code must do is undecided.
   Test: can you name two concrete, reasonable implementations that both satisfy the prompt but give different results (or different side effects) for the same input?
   1 e.g. "Sort the records" (by which field? ascending or descending?); "Remove duplicates from the list" (keep the first or the last? in place or a copy?); a request for "some way to" change behaviour that never says what the result should be.
   0 e.g. "Return the squares of the numbers in a list, in the same order"; a bug report that states the expected result.
   Not func: unclear inputs (that is param), unnamed helpers (dep), unknown project code (ctx).

2. Parametric (param): the meaning of an INPUT the prompt mentions is unclear.
   Test: does the prompt mention an input (argument, value, option, setting) whose type, format, unit or valid range you would have to guess, AND would different guesses lead to different code?
   1 e.g. "threshold" with no unit (percent? count? similarity?); "date" with no format; "level" without saying what 0 or negative values mean.
   0 e.g. the input is described or obvious from its description ("a list of integers", "keys: indexes or keys of the items to include"); the prompt mentions no inputs.
   Judge only inputs the prompt mentions.

3. Dependency (dep): the code needs an EXTERNAL helper the prompt does not name.
   Test: does a correct solution have to call an existing function, class, module, library or service that is NOT named in the prompt, and that you could not reasonably write yourself or take from the Python standard library?
   1 e.g. "Validate the payload against the schema" (which validator?); "Send the alert" (through which client or service?).
   0 e.g. every helper needed is named, even if its API is not explained (that is ctx); the task can be done with plain Python or the standard library.
   A named project class or function whose API you do not know is ctx, not dep.

4. Contextual (ctx): the prompt relies on PROJECT-SPECIFIC knowledge it does not provide.
   Test: does the prompt refer to project-specific classes, objects, attributes, settings, file formats or conventions whose definition you would need and that the prompt does not give?
   1 e.g. "Check that the given snapshot is a valid parent of the current repository snapshot" (needs the project's snapshot structure); "Format the error the way the rest of the service does".
   0 e.g. self-contained tasks on standard types ("Return the number of words in a sentence, splitting on whitespace").

Issue reports about an existing project (e.g. a ticket in a large framework):
   ctx = 1 whenever the fix must change existing project code that is not shown (almost always).
   func = 1 only if the issue leaves the desired behaviour open (several options, or no concrete outcome); 0 if the expected behaviour is stated.
   dep = 1 only if the fix needs an external library or service that the issue does not name; parts of the project itself count as ctx, not dep.
   param: apply the normal test to the values the issue mentions.

Respond with ONLY one JSON object, no markdown:
{"func": 0 or 1, "param": 0 or 1, "dep": 0 or 1, "ctx": 0 or 1, "why": "one short phrase for each type marked 1"}"""

# v3: the paper's own definitions (Section 3.2, Eqs. 2-5) turned into detection criteria.
# Fixes v2, which had moved named-but-undescribed code units from Dependency into Contextual,
# contrary to Eq. 4 ("not sufficiently identified or described"). One test ties the types
# together: would a developer have to ask a clarifying question of that type? Examples are
# invented, not taken from the benchmark.
SYSTEM_PROMPT_V3 = """You are annotating code-generation prompts for four types of ambiguity. You see ONLY the prompt text: no code, no function signature, no repository.

Core test for every type: a type is present (1) only if a competent developer who receives just this prompt would have to ask a clarifying question of that type before writing correct code, AND different plausible answers to that question would lead to different code. If a reasonable developer would simply make the obvious choice, mark 0. Shortness alone is never ambiguity. Judge each type on its own; a prompt can have several types or none.

1. Functional (func). Question: "What exactly should the code do?"
   Mark 1 when the prompt admits at least two plausible behaviours that give different results or side effects for some input (for example: which order, which items to keep, what to return when nothing matches, in place or a copy), and the prompt does not decide between them.
   Mark 0 when the behaviour is determined, even if the prompt is short, or when the only open points are about inputs (param), code units to use (dep) or project conventions (ctx).
   1 e.g. "Remove duplicates from the list" (keep the first or the last occurrence? modify the list in place?).
   0 e.g. "Return the squares of the numbers in a list, in the same order".

2. Parametric (param). Question: "What exactly does this input mean?"
   Mark 1 when the prompt mentions an input (argument, value, option, setting) whose type, format, range, unit, default behaviour or role is missing, and different readings would change the code.
   Mark 0 when every mentioned input is described or obvious from its description, or when the prompt mentions no inputs.
   1 e.g. "Keep only the results above the threshold" (a percentage, a count or a score?).
   0 e.g. "Given a list of integers, return their sum".

3. Dependency (dep). Question: "Which existing function, class, module or utility should the code use, and how is it called?"
   Mark 1 when a correct solution must use an existing code unit (in the project or in a library) that the prompt does not name, OR that the prompt names but whose interface (arguments, return value, behaviour) the solution needs and the prompt does not describe.
   Mark 0 when the task can be written with the language and its standard library alone; when every code unit the solution needs is named and described well enough to use; or when the code only uses the obvious standard behaviour of the object it belongs to (for example a dict-like class removing one of its own items).
   1 e.g. "Validate the request body before saving it" (with which existing validator?); "Wrap the rows in a ResultSet and return it" (ResultSet is named but how to build one is not described).
   0 e.g. "Return the larger of two numbers using the built-in max function".

4. Contextual (ctx). Question: "How is this done in this project?"
   Mark 1 when correct code depends on project-level knowledge that is not a single code unit and is not given: a convention, data format or schema, configuration, naming rule, error or logging style, or domain rule of the project.
   Mark 0 when no such knowledge is needed. Do not mark ctx just because the code is a method of a class, because a project or library name appears, or because a code unit is not explained (that is dep).
   1 e.g. "Return the error in the service's standard error format"; "Name the cache file according to our naming scheme".
   0 e.g. "Return the number of words in a sentence, splitting on whitespace".

Boundary between dep and ctx: a specific code unit that the solution has to call or build is dep; a project-wide convention, format or rule is ctx. Both can be 1 for the same prompt.

Issue reports about an existing project (for example a ticket in a large framework):
   The code to be changed is the target of the task, not a dependency, and the fact that it is not shown is not ambiguity by itself.
   func = 1 only if the issue leaves the desired behaviour open (several options, or no concrete outcome); 0 if the expected behaviour is stated.
   param: apply the normal test to the values, options and settings the issue mentions.
   dep = 1 only if the fix must call or build another existing function, class or module that the issue does not name or describe.
   ctx = 1 only if the expected behaviour depends on a project convention, format or rule that the issue does not state (for example "make it consistent with the other backends" without saying how they behave).

Respond with ONLY one JSON object, no markdown:
{"func": 0 or 1, "param": 0 or 1, "dep": 0 or 1, "ctx": 0 or 1, "why": "one short phrase for each type marked 1"}"""

# v3.1: v3 with sharper thresholds for Functional and Parametric only. The v3 calibration showed the
# models read these two types the same way but disagreed on whether unstated edge cases, error
# handling and inferable input types count. Dependency and Contextual text is unchanged.
SYSTEM_PROMPT_V3_1 = """You are annotating code-generation prompts for four types of ambiguity. You see ONLY the prompt text: no code, no function signature, no repository.

Core test for every type: a type is present (1) only if a competent developer who receives just this prompt would have to ask a clarifying question of that type before writing correct code, AND different plausible answers to that question would lead to different code. If a reasonable developer would simply make the obvious choice, mark 0. Shortness alone is never ambiguity. Judge each type on its own; a prompt can have several types or none.

1. Functional (func). Question: "What exactly should the code do?"
   Mark 1 only when the MAIN behaviour is open: for ordinary, valid input, at least two plausible implementations would return different results or have different side effects (for example: which order, which items to keep, what exactly to return), and the prompt does not decide between them.
   Do NOT count: unstated error handling, behaviour on invalid, missing or empty input, rare edge cases, or the exact names of things the developer creates, unless the prompt itself raises them or they are central to the task. Also mark 0 when the only open points are about inputs (param), code units to use (dep) or project conventions (ctx).
   1 e.g. "Remove duplicates from the list" (keep the first or the last occurrence? modify the list in place?).
   0 e.g. "Return the squares of the numbers in a list, in the same order"; "Return the user's age in whole years from their birth date" (what to do with a missing birth date is an edge case, not the main behaviour).

2. Parametric (param). Question: "What exactly does this input mean?"
   Mark 1 only when the meaning of an input the prompt mentions cannot be inferred from its name, its description and the task, and plausible readings would change the main code (for example: its unit or scale, its format, or which of several kinds of value it is).
   Do NOT count: a missing type annotation when the name and the task make the type clear; whether an input may also be None or empty (that is an edge case); the default value of an option, unless the main behaviour depends on it. Mark 0 when the prompt mentions no inputs.
   1 e.g. "Keep only the results above the threshold" (a percentage, a count or a score?).
   0 e.g. "Given a list of integers, return their sum"; "Download the page at the given url and return its HTML" (url is clearly a URL string).

3. Dependency (dep). Question: "Which existing function, class, module or utility should the code use, and how is it called?"
   Mark 1 when a correct solution must use an existing code unit (in the project or in a library) that the prompt does not name, OR that the prompt names but whose interface (arguments, return value, behaviour) the solution needs and the prompt does not describe.
   Mark 0 when the task can be written with the language and its standard library alone; when every code unit the solution needs is named and described well enough to use; or when the code only uses the obvious standard behaviour of the object it belongs to (for example a dict-like class removing one of its own items).
   1 e.g. "Validate the request body before saving it" (with which existing validator?); "Wrap the rows in a ResultSet and return it" (ResultSet is named but how to build one is not described).
   0 e.g. "Return the larger of two numbers using the built-in max function".

4. Contextual (ctx). Question: "How is this done in this project?"
   Mark 1 when correct code depends on project-level knowledge that is not a single code unit and is not given: a convention, data format or schema, configuration, naming rule, error or logging style, or domain rule of the project.
   Mark 0 when no such knowledge is needed. Do not mark ctx just because the code is a method of a class, because a project or library name appears, or because a code unit is not explained (that is dep).
   1 e.g. "Return the error in the service's standard error format"; "Name the cache file according to our naming scheme".
   0 e.g. "Return the number of words in a sentence, splitting on whitespace".

Boundary between dep and ctx: a specific code unit that the solution has to call or build is dep; a project-wide convention, format or rule is ctx. Both can be 1 for the same prompt.

Issue reports about an existing project (for example a ticket in a large framework):
   The code to be changed is the target of the task, not a dependency, and the fact that it is not shown is not ambiguity by itself.
   func = 1 only if the issue leaves the desired behaviour open (several options, or no concrete outcome); 0 if the expected behaviour is stated.
   param: apply the normal test to the values, options and settings the issue mentions.
   dep = 1 only if the fix must call or build another existing function, class or module that the issue does not name or describe.
   ctx = 1 only if the expected behaviour depends on a project convention, format or rule that the issue does not state (for example "make it consistent with the other backends" without saying how they behave).

Respond with ONLY one JSON object, no markdown:
{"func": 0 or 1, "param": 0 or 1, "dep": 0 or 1, "ctx": 0 or 1, "why": "one short phrase for each type marked 1"}"""

# v3.2: v3.1 with the BROAD Contextual reading, chosen after the human check (2026-12-23). Both human
# annotators put missing project code (classes, functions, the code being changed) under Contextual
# (~77% positive). Functional, Parametric and Dependency text is word-for-word v3.1 (the v3.1
# Dependency reading, "not named or not described" = paper Eq. 4, matched the humans better than they
# matched each other). A named but undescribed project unit is both dep and ctx.
SYSTEM_PROMPT_V3_2 = 'You are annotating code-generation prompts for four types of ambiguity. You see ONLY the prompt text: no code, no function signature, no repository.\n\nCore test for every type: a type is present (1) only if a competent developer who receives just this prompt would have to ask a clarifying question of that type before writing correct code, AND different plausible answers to that question would lead to different code. If a reasonable developer would simply make the obvious choice, mark 0. Shortness alone is never ambiguity. Judge each type on its own; a prompt can have several types or none.\n\n1. Functional (func). Question: "What exactly should the code do?"\n   Mark 1 only when the MAIN behaviour is open: for ordinary, valid input, at least two plausible implementations would return different results or have different side effects (for example: which order, which items to keep, what exactly to return), and the prompt does not decide between them.\n   Do NOT count: unstated error handling, behaviour on invalid, missing or empty input, rare edge cases, or the exact names of things the developer creates, unless the prompt itself raises them or they are central to the task. Also mark 0 when the only open points are about inputs (param), code units to use (dep) or project conventions (ctx).\n   1 e.g. "Remove duplicates from the list" (keep the first or the last occurrence? modify the list in place?).\n   0 e.g. "Return the squares of the numbers in a list, in the same order"; "Return the user\'s age in whole years from their birth date" (what to do with a missing birth date is an edge case, not the main behaviour).\n\n2. Parametric (param). Question: "What exactly does this input mean?"\n   Mark 1 only when the meaning of an input the prompt mentions cannot be inferred from its name, its description and the task, and plausible readings would change the main code (for example: its unit or scale, its format, or which of several kinds of value it is).\n   Do NOT count: a missing type annotation when the name and the task make the type clear; whether an input may also be None or empty (that is an edge case); the default value of an option, unless the main behaviour depends on it. Mark 0 when the prompt mentions no inputs.\n   1 e.g. "Keep only the results above the threshold" (a percentage, a count or a score?).\n   0 e.g. "Given a list of integers, return their sum"; "Download the page at the given url and return its HTML" (url is clearly a URL string).\n\n3. Dependency (dep). Question: "Which existing function, class, module or utility should the code use, and how is it called?"\n   Mark 1 when a correct solution must use an existing code unit (in the project or in a library) that the prompt does not name, OR that the prompt names but whose interface (arguments, return value, behaviour) the solution needs and the prompt does not describe.\n   Mark 0 when the task can be written with the language and its standard library alone; when every code unit the solution needs is named and described well enough to use; or when the code only uses the obvious standard behaviour of the object it belongs to (for example a dict-like class removing one of its own items).\n   1 e.g. "Validate the request body before saving it" (with which existing validator?); "Wrap the rows in a ResultSet and return it" (ResultSet is named but how to build one is not described).\n   0 e.g. "Return the larger of two numbers using the built-in max function".\n\n4. Contextual (ctx). Question: "What do I need to know about this repository that the prompt does not give me?"\n   Mark 1 when correct code depends on repository-level knowledge that the prompt does not provide: the project\'s own classes, functions, attributes or data structures that the code must use or change, the existing project code being modified, or the project\'s conventions, data formats, configuration, naming rules, error or logging style, or domain rules.\n   Mark 0 when the task is self-contained: a competent developer could write correct code from the prompt alone, using the language, its standard library and well-known public libraries.\n   1 e.g. "Return the error in the service\'s standard error format"; "Wrap the rows in a ResultSet and return it" (how the project\'s ResultSet is built is not given); "Make the cache drop stale entries on reload" (the project\'s cache code is not shown).\n   0 e.g. "Return the number of words in a sentence, splitting on whitespace".\n\nBoundary between dep and ctx: dep is about a specific code unit the solution must call or build that the prompt does not name or does not describe; ctx is about repository knowledge the prompt does not provide, including the project\'s own code. A named project class or function whose interface is not described is therefore both dep and ctx. A project convention, format or rule with no single code unit is ctx only.\n\nIssue reports about an existing project (for example a ticket in a large framework):\n   The code to be changed is the target of the task, not a dependency.\n   func = 1 only if the issue leaves the desired behaviour open (several options, or no concrete outcome); 0 if the expected behaviour is stated.\n   param: apply the normal test to the values, options and settings the issue mentions.\n   dep = 1 only if the fix must call or build another existing function, class or module that the issue does not name or describe.\n   ctx = 1 whenever a correct fix depends on how the existing project code works, which is the normal case for a change inside a large project; ctx = 0 only if the issue itself fully describes what to write.\n\nRespond with ONLY one JSON object, no markdown:\n{"func": 0 or 1, "param": 0 or 1, "dep": 0 or 1, "ctx": 0 or 1, "why": "one short phrase for each type marked 1"}'

DEFS = {"v1": SYSTEM_PROMPT, "v2": SYSTEM_PROMPT_V2, "v3": SYSTEM_PROMPT_V3, "v3.1": SYSTEM_PROMPT_V3_1, "v3.2": SYSTEM_PROMPT_V3_2}
MAX_TOKENS = 1024             # raise (--max-tokens) for reasoning models: their thinking counts against it
GEMINI_INTERVAL = 4.5          # seconds between Gemini calls: free tier allows 15 requests/minute


def norm(t):
    return re.sub(r"\s+", " ", str(t)).strip()


def sha(t):
    return hashlib.sha256(t.encode("utf-8")).hexdigest()[:16]


def load_prompts():
    df = pd.read_excel(ANNOTATIONS)
    df["prompt"] = df["prompt"].fillna("").astype(str)
    df["key"] = df["prompt"].map(norm)
    df = df[df["key"].str.len() > 0]
    rows = []
    for k, x in df.groupby("key", sort=False):
        rows.append({"prompt_id": sha(k), "source": x["source_dataset"].iloc[0], "n_rows": len(x),
                     "prompt": x["prompt"].iloc[0],
                     **{f"old_{c}": round(float(x[o].mean()), 3) for c, o in zip(KEYS, OLD)}})
    return pd.DataFrame(rows), df


def parse(reply):
    i, j = reply.find("{"), reply.rfind("}")
    try:
        d = json.loads(reply[i:j + 1] if 0 <= i < j else reply)
    except json.JSONDecodeError:
        m = re.search(r"\{.*?\}", reply, re.S)
        d = json.loads(m.group(0) if m else reply)
    out = {k: int(d[k]) for k in KEYS}
    if any(v not in (0, 1) for v in out.values()):
        raise ValueError(f"labels not 0/1: {d}")
    return out


def annotate(spec, prompts, fake, log, system=SYSTEM_PROMPT, stage="stage1_relabel_prompt_only"):
    """Label every prompt with one annotator. Cached in OUT/raw/<annotator>.jsonl."""
    path = os.path.join(OUT, "raw", re.sub(r"[^A-Za-z0-9._-]", "_", spec) + ".jsonl")
    done = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if r.get("labels"):
                done[r["prompt_id"]] = r
    manual = spec.startswith("manual:")
    if not fake and not manual:
        from llm_client import chat
    todo = prompts[~prompts["prompt_id"].isin(done)]
    log(f"{spec}: {len(done)} cached, {len(todo)} to label")
    if manual:      # imported with import_chat_labels.py; nothing to call
        if len(todo):
            log(f"  {spec}: {len(todo)} prompts have no imported label (manual annotator, not called)")
        return {pid: rec["labels"] for pid, rec in done.items()}
    fails_in_row = 0
    pace = GEMINI_INTERVAL if (spec.startswith("gemini:") and not fake) else 0.0
    last = 0.0
    with open(path, "a", encoding="utf-8") as f:
        for i, r in enumerate(todo.itertuples(), 1):
            rec = {"prompt_id": r.prompt_id, "annotator": spec, "labels": None, "error": None}
            for attempt in range(3):
                try:
                    if fake:   # deterministic stand-in: noisy copy of the old labels
                        rng = random.Random(f"{spec}{r.prompt_id}")
                        reply = json.dumps({k: int((getattr(r, f"old_{k}") >= .5) ^ (rng.random() < .15)) for k in KEYS})
                    else:
                        time.sleep(max(0.0, pace - (time.time() - last))); last = time.time()
                        reply = chat(f"## Code Generation Prompt:\n{r.prompt}", spec=spec, system=system,
                                     temperature=0.0, max_tokens=MAX_TOKENS, json_mode=True, retries=1,
                                     stage=stage, meta={"prompt_id": r.prompt_id})
                    rec["labels"], rec["error"] = parse(reply), None
                    break
                except Exception as e:                       # noqa: BLE001
                    rec["error"] = f"{type(e).__name__}: {str(e)[:200]}"
                    rate_limited = "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)
                    time.sleep(30 if rate_limited else 2 ** attempt)
            f.write(json.dumps(rec) + "\n"); f.flush()
            if rec["labels"]:
                done[r.prompt_id] = rec; fails_in_row = 0
            else:
                fails_in_row += 1
                if fails_in_row >= 5:
                    log(f"  {spec}: STOPPED after 5 failed prompts in a row. Last error: {rec['error']}")
                    break
            if i % 25 == 0 or i == len(todo):
                log(f"  {spec}: {i}/{len(todo)} done, {len(done)} labelled so far")
    return {pid: rec["labels"] for pid, rec in done.items()}


def cohen(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean(); pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def fleiss(M):
    """M: items x raters of 0/1, no missing values."""
    n = M.shape[1]; p1 = M.sum(1)
    P = ((p1 * (p1 - 1) + (n - p1) * (n - p1 - 1)) / (n * (n - 1))).mean()
    pj = M.mean(); Pe = pj ** 2 + (1 - pj) ** 2
    return float("nan") if Pe == 1 else (P - Pe) / (1 - Pe)


def human_sheet(prompts, n=100, seed=42):
    """Random sample, stratified by source, blinded (no LLM or old labels shown)."""
    n = min(n, len(prompts)); frac = n / len(prompts)
    s = pd.concat([x.sample(max(1, round(len(x) * frac)), random_state=seed)
                   for _, x in prompts.groupby("source", sort=True)])
    s = s.sample(frac=1, random_state=seed).head(n)
    sheet = s[["prompt_id", "source", "prompt"]].copy()
    for t in TYPES:
        sheet[t] = ""
    sheet["notes"] = ""
    defs = pd.DataFrame({"type": TYPES, "definition": [
        "The intended behaviour is underspecified: more than one valid interpretation of what the function should do.",
        "Parameters are named but their meaning, format, type or valid range is not specified.",
        "Required external functions, modules or classes are not named or imported.",
        "The prompt assumes repository-level knowledge (project classes, conventions, configs) that is not provided."]})
    for who in ("A", "B"):
        with pd.ExcelWriter(os.path.join(OUT, f"human_audit_annotator_{who}.xlsx")) as w:
            pd.DataFrame({"instructions": [
                "Read only the prompt. For each type write 1 if that ambiguity is present in the prompt, else 0.",
                "Label independently: do not discuss items with the other annotator until both sheets are done.",
                "A prompt can have several types or none. Mark 1 only for genuine ambiguity, not brevity."]}).to_excel(w, sheet_name="instructions", index=False)
            defs.to_excel(w, sheet_name="definitions", index=False)
            sheet.to_excel(w, sheet_name="labels", index=False)
    return len(sheet)


def compare(C, annotators, baseline_csv):
    """Agreement of an earlier run (e.g. v1 definitions) and this run on the same prompts."""
    B = pd.read_csv(baseline_csv)
    cols = [f"{k}@{s}" for s in annotators for k in KEYS]
    B = B.dropna(subset=[c for c in cols if c in B.columns])
    ids = sorted(set(C["prompt_id"]) & set(B["prompt_id"]))
    if not ids or not all(c in B.columns for c in cols):
        return {"prompts": 0, "note": "baseline has no overlapping prompts or different annotators"}
    X, Y = B.set_index("prompt_id").loc[ids], C.set_index("prompt_id").loc[ids]
    out = {"prompts": len(ids), "per_type": {}}
    for k, t in zip(KEYS, TYPES):
        Mb = X[[f"{k}@{s}" for s in annotators]].values.astype(int)
        Mn = Y[[f"{k}@{s}" for s in annotators]].values.astype(int)
        out["per_type"][t] = {
            "fleiss_before": round(fleiss(Mb), 3), "fleiss_now": round(fleiss(Mn), 3),
            "unanimous_before": float((Mb.min(1) == Mb.max(1)).mean()), "unanimous_now": float((Mn.min(1) == Mn.max(1)).mean()),
            "prevalence": {s: {"before": round(float(X[f"{k}@{s}"].mean()), 2), "now": round(float(Y[f"{k}@{s}"].mean()), 2)}
                           for s in annotators}}
    out["mean_fleiss_before"] = round(float(np.nanmean([v["fleiss_before"] for v in out["per_type"].values()])), 3)
    out["mean_fleiss_now"] = round(float(np.nanmean([v["fleiss_now"] for v in out["per_type"].values()])), 3)
    agree4 = lambda D: int(np.all([D[[f"{k}@{s}" for s in annotators]].nunique(axis=1).eq(1) for k in KEYS], axis=0).sum())
    out["all_four_before"], out["all_four_now"] = agree4(X), agree4(Y)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotators", nargs="+", default=DEFAULT_ANNOTATORS)
    ap.add_argument("--limit", type=int, default=None, help="label only the first N prompts (test run)")
    ap.add_argument("--fake", action="store_true", help="offline test with stand-in annotators (no API calls)")
    ap.add_argument("--check", action="store_true", help="only test each annotator's key with one call")
    ap.add_argument("--defs", choices=sorted(DEFS), default="v1",
                    help="type definitions: v1 = original taxonomy text, v2 = tightened tests (own output folder)")
    ap.add_argument("--ids", default=None, help="CSV with a prompt_id column: label only these prompts")
    ap.add_argument("--max-tokens", type=int, default=1024,
                    help="output budget per call; use 8000+ for reasoning models (gpt-5*, o3, ...)")
    ap.add_argument("--baseline", default=None,
                    help="labels_majority.csv of an earlier run: compare agreement on the same prompts")
    a = ap.parse_args()
    global OUT, MAX_TOKENS
    MAX_TOKENS = a.max_tokens
    system = DEFS[a.defs]
    stage = "stage1_relabel_prompt_only" + ("" if a.defs == "v1" else f"_{a.defs}")
    if a.defs != "v1":
        OUT = f"{OUT}_{a.defs.replace('.', '_')}"
    if a.fake:
        OUT = os.path.join(OUT, "_fake")
    os.makedirs(os.path.join(OUT, "raw"), exist_ok=True)
    os.environ.setdefault("PCA_RUN_LOG", os.path.join(OUT, "llm_calls.jsonl"))
    logf = open(os.path.join(OUT, "log.txt"), "a", encoding="utf-8")

    def log(m):
        print(m, flush=True); logf.write(m + "\n"); logf.flush()

    if not a.fake:   # stop before any call if a key is missing (key values are never printed)
        from llm_client import PROVIDERS, split_spec
        called = [s for s in a.annotators if not s.startswith("manual:")]
        missing = sorted({PROVIDERS[split_spec(s)[0]]["key_env"] for s in called
                          if not os.environ.get(PROVIDERS[split_spec(s)[0]]["key_env"])})
        if missing:
            sys.exit(f"Set these environment variables first: {', '.join(missing)}")
        from llm_client import chat
        bad = []
        for s_ in called:            # one cheap call per annotator before spending anything else
            try:
                parse(chat("## Code Generation Prompt:\nReturn the sum of two integers a and b.", spec=s_,
                           system=system, temperature=0.0, max_tokens=MAX_TOKENS, json_mode=True, retries=1,
                           stage="stage1_relabel_check"))
                log(f"key check OK: {s_}")
            except Exception as e:   # noqa: BLE001
                bad.append(s_); log(f"key check FAILED: {s_}: {type(e).__name__}: {str(e)[:300]}")
        if bad:
            sys.exit(f"Fix these annotators first: {bad}")
        if a.check:
            log("Key check passed.")
            sys.exit(0)

    prompts, rows = load_prompts()
    log(f"{len(rows)} labelled rows with a prompt -> {len(prompts)} unique prompts "
        f"({prompts['source'].value_counts().to_dict()})")
    all_prompts = prompts
    if a.ids:
        want = pd.read_csv(a.ids)["prompt_id"].astype(str)
        prompts = prompts[prompts["prompt_id"].isin(set(want))]
        log(f"--ids: labelling {len(prompts)} prompts listed in {a.ids} ({prompts['source'].value_counts().to_dict()})")
    if a.limit:
        prompts = prompts.head(a.limit)
        log(f"--limit: labelling the first {len(prompts)} prompts only")
    prompts.to_csv(os.path.join(OUT, "prompts.csv"), index=False)

    log(f"Definitions: {a.defs}; output folder: {OUT}")
    labels = {spec: annotate(spec, prompts, a.fake, log, system, stage) for spec in a.annotators}

    # long and wide tables
    long = [{"prompt_id": pid, "annotator": s, **lab} for s, d in labels.items() for pid, lab in d.items()]
    pd.DataFrame(long).to_csv(os.path.join(OUT, "labels_by_annotator.csv"), index=False)
    W = prompts[["prompt_id", "source", "n_rows"] + [f"old_{k}" for k in KEYS]].copy()
    W = pd.concat([W, pd.DataFrame({f"{k}@{s}": W["prompt_id"].map(lambda p, d=d, k=k: d.get(p, {}).get(k, np.nan))
                                    for s, d in labels.items() for k in KEYS})], axis=1)
    complete = W[[f"{k}@{s}" for s in a.annotators for k in KEYS]].notna().all(axis=1)
    extra = {}
    for k in KEYS:
        votes = W[[f"{k}@{s}" for s in a.annotators]]
        extra[k] = (votes.mean(axis=1) >= 0.5).astype("Int64").where(votes.notna().sum(axis=1) > 0)
        extra[f"{k}_unanimous"] = votes.nunique(axis=1).eq(1) & votes.notna().all(axis=1)
    W = pd.concat([W, pd.DataFrame(extra)], axis=1)
    W.to_csv(os.path.join(OUT, "labels_majority.csv"), index=False)

    # agreement statistics on prompts every annotator labelled
    C = W[complete]
    if len(C) == 0:
        log(f"No prompt was labelled by all annotators ({ {s: len(d) for s, d in labels.items()} } labelled). "
            "See the errors in raw/*.jsonl; no agreement statistics written.")
        if not (a.ids or a.defs != "v1"):
            human_sheet(all_prompts)
        return
    rep = {"unique_prompts": int(len(prompts)), "labelled_by_all": int(complete.sum()),
           "failed_calls": {s: int(len(prompts) - len(d)) for s, d in labels.items()},
           "prevalence": {}, "pairwise_cohen_kappa": {}, "fleiss_kappa": {}, "unanimous": {},
           "majority_vs_released": {}}
    for k, t in zip(KEYS, TYPES):
        M = C[[f"{k}@{s}" for s in a.annotators]].values.astype(int)
        rep["prevalence"][t] = {**{s: round(float(C[f"{k}@{s}"].mean()), 3) for s in a.annotators},
                                "majority": round(float(C[k].astype(float).mean()), 3),
                                "released_labels": round(float((C[f"old_{k}"] >= .5).mean()), 3)}
        rep["pairwise_cohen_kappa"][t] = {f"{x} vs {y}": round(cohen(C[f"{k}@{x}"], C[f"{k}@{y}"]), 3)
                                          for x, y in combinations(a.annotators, 2)}
        rep["fleiss_kappa"][t] = round(fleiss(M), 3) if M.shape[1] > 1 else None
        rep["unanimous"][t] = round(float(C[f"{k}_unanimous"].mean()), 3)
        rep["majority_vs_released"][t] = {
            "kappa": round(cohen(C[k].astype(int), (C[f"old_{k}"] >= .5).astype(int)), 3),
            "agreement": round(float((C[k].astype(int) == (C[f"old_{k}"] >= .5)).mean()), 3)}
    rep["mean_fleiss_kappa"] = round(float(np.nanmean([v for v in rep["fleiss_kappa"].values() if v is not None])), 3) \
        if len(a.annotators) > 1 else None
    rep["definitions"] = a.defs
    rep["human_audit_items"] = human_sheet(all_prompts) if not (a.ids or a.defs != "v1") else 0
    if a.baseline:
        rep["baseline"] = compare(C, a.annotators, a.baseline)
    json.dump(rep, open(os.path.join(OUT, "agreement.json"), "w"), indent=2)

    L = [f"# Prompt-only relabelling pilot (definitions {a.defs})", "",
         f"Unique prompts: {rep['unique_prompts']}; labelled by all {len(a.annotators)} annotators: {rep['labelled_by_all']}. "
         f"Failed calls: {rep['failed_calls']}.", "",
         "| Type | Fleiss κ | Unanimous | Majority prevalence | Released-label prevalence | κ majority vs released |",
         "|---|---|---|---|---|---|"]
    for t in TYPES:
        L.append(f"| {t} | {rep['fleiss_kappa'][t]} | {rep['unanimous'][t]:.0%} | {rep['prevalence'][t]['majority']} | "
                 f"{rep['prevalence'][t]['released_labels']} | {rep['majority_vs_released'][t]['kappa']} |")
    L += ["", f"Mean Fleiss κ: **{rep['mean_fleiss_kappa']}** (0.41–0.60 moderate, 0.61–0.80 substantial).", "",
          "Pairwise Cohen κ:", "```", json.dumps(rep["pairwise_cohen_kappa"], indent=1), "```", "",
          (f"Human audit sheets: human_audit_annotator_A.xlsx / _B.xlsx ({rep['human_audit_items']} prompts, blinded)."
           if rep["human_audit_items"] else "")]
    if a.baseline and "per_type" not in rep["baseline"]:
        L += ["", f"Baseline comparison skipped: {rep['baseline'].get('note')}"]
    elif a.baseline:
        b = rep["baseline"]
        L += ["", f"## Same {b['prompts']} prompts: earlier run vs this run", "",
              "| Type | Fleiss κ before | Fleiss κ now | All agree before | All agree now | "
              + " | ".join(f"{s.split(':')[-1]} positive before→now" for s in a.annotators) + " |",
              "|---|---|---|---|---|" + "---|" * len(a.annotators)]
        for t in TYPES:
            x = b["per_type"][t]
            L.append(f"| {t} | {x['fleiss_before']} | {x['fleiss_now']} | {x['unanimous_before']:.0%} | {x['unanimous_now']:.0%} | "
                     + " | ".join(f"{x['prevalence'][s]['before']}→{x['prevalence'][s]['now']}" for s in a.annotators) + " |")
        L += ["", f"Mean Fleiss κ: before **{b['mean_fleiss_before']}**, now **{b['mean_fleiss_now']}**. "
                  f"Prompts where all annotators agree on all four types: {b['all_four_before']} → {b['all_four_now']}."]
    open(os.path.join(OUT, "report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    log("\n".join(L))


if __name__ == "__main__":
    main()
