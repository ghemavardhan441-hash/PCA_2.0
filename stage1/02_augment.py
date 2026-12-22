"""Step 0b (optional): synthetic training prompts generated with gpt-4.1-mini (temperature 0.9/0.95).
NOT needed to reproduce results -- the generated samples are shipped in data/augmented_all_combined.json
(= 400 round-1 samples + 130 dependency-focused samples). Regenerating gives different samples.
These labels are produced by the generating LLM itself and were not manually checked.
Set OPENAI_API_KEY in your environment."""
import json, time, argparse
from openai import OpenAI
from tqdm import tqdm

client = OpenAI()

# ---------- round 1 ----------
PROMPT_R1 = """You are an expert at writing code-generation prompts for Python functions.

Generate a REALISTIC code-generation prompt (the kind a developer would write as a docstring or task description) that {condition}.

The prompt should look like real developer documentation — function descriptions, parameter lists, return types, etc. Similar to prompts from CoderEval or SWE-bench datasets.

IMPORTANT:
- Make it look natural, not artificially constructed
- Vary the domains: web frameworks, data processing, ML, APIs, databases, file I/O, etc.
- Vary lengths: some short (2-3 lines), some medium (5-8 lines), some detailed
- Include realistic function/parameter names

After the prompt, also provide the binary labels for ALL FOUR ambiguity types.

Respond ONLY with JSON (no markdown):
{{
    "prompt": "the generated code-generation prompt text",
    "func": 0 or 1,
    "param": 0 or 1,
    "dep": 0 or 1,
    "ctx": 0 or 1
}}"""

# Define what we need more of — target conditions for each weak label
TARGETS_R1 = [
    # === PARAMETRIC AMBIGUITY (need more positive AND negative) ===
    {"condition": "HAS Parametric Ambiguity — parameter types/formats/ranges are UNCLEAR or MISSING. E.g., a 'threshold' with no indication if it's a float 0-1, percentage, or count; a 'data' param with no type hint", "count": 60},
    {"condition": "has NO Parametric Ambiguity — all parameters have CLEAR types, formats, ranges, and descriptions. E.g., ':param threshold: float between 0.0 and 1.0, similarity cutoff'", "count": 40},

    # === DEPENDENCY AMBIGUITY (need more positive AND negative) ===
    {"condition": "HAS Dependency Ambiguity — references external functions, classes, or modules WITHOUT naming/importing them. E.g., 'validate the input' without naming the validator, 'return a Structure object' without defining Structure", "count": 70},
    {"condition": "has NO Dependency Ambiguity — all required functions, classes, modules are explicitly named or self-contained. E.g., 'import json; use json.loads() to parse'", "count": 40},

    # === CONTEXTUAL AMBIGUITY (need more positive AND negative) ===
    {"condition": "HAS Contextual Ambiguity — assumes repo-level knowledge NOT provided. E.g., 'follow our standard error format', 'use the project's config loader', 'compatible with existing pipeline'", "count": 60},
    {"condition": "has NO Contextual Ambiguity — fully self-contained, requires NO knowledge of any codebase or repo conventions", "count": 40},

    # === MIXED: multiple ambiguities present ===
    {"condition": "HAS BOTH Parametric AND Dependency ambiguity simultaneously — parameters are unclear AND external dependencies are unnamed", "count": 30},
    {"condition": "HAS BOTH Dependency AND Contextual ambiguity — uses unnamed helpers AND assumes repo knowledge", "count": 30},
    {"condition": "has ZERO ambiguity of any kind — completely clear, self-contained, well-documented prompt with explicit types, named dependencies, and no assumed context", "count": 30},
]


DOMAINS_R1 = ['web API', 'data pipeline', 'ML model', 'file processing', 'database query',
              'authentication', 'serialization', 'caching', 'logging', 'testing']

# ---------- round 2 (dependency-focused) ----------
PROMPT_R2 = """You are an expert at writing code-generation prompts for Python functions.

Generate a REALISTIC code-generation prompt (the kind a developer would write as a docstring or task description) that {condition}.

The prompt should look like real developer documentation — function descriptions, parameter lists, return types, etc. Similar to prompts from CoderEval or SWE-bench datasets.

IMPORTANT:
- Make it look natural, not artificially constructed
- Vary the domains: web frameworks, data processing, ML, APIs, databases, file I/O, etc.
- Vary lengths: some short (2-3 lines), some medium (5-8 lines), some detailed
- Include realistic function/parameter names

Respond ONLY with JSON (no markdown):
{{"prompt": "the generated prompt", "func": 0 or 1, "param": 0 or 1, "dep": 0 or 1, "ctx": 0 or 1}}"""

TARGETS_R2 = [
    {"condition": "HAS Dependency Ambiguity — references external classes, helpers, utilities, validators, serializers, or factory functions WITHOUT naming or importing them. E.g., 'return a Response object' without specifying which Response class, 'call the validator' without naming it, 'use the ORM model' without import", "count": 40},
    {"condition": "HAS Dependency Ambiguity — uses custom project-specific classes like Structure, Node, Handler, Registry, Config WITHOUT defining or importing them, and the prompt just assumes they exist", "count": 30},
    {"condition": "has NO Dependency Ambiguity — every function, class, and module used is explicitly named with import paths or is a Python builtin. Fully self-contained, no mystery helpers", "count": 20},
    {"condition": "HAS BOTH Dependency AND Parametric ambiguity — unnamed external helpers AND unclear parameter types/formats", "count": 20},
    {"condition": "HAS BOTH Dependency AND Contextual ambiguity — unnamed helpers AND assumes knowledge of the codebase conventions", "count": 20},
]


DOMAINS_R2 = ['web API', 'data pipeline', 'ML training', 'file parser', 'database ORM',
              'auth middleware', 'serializer', 'cache layer', 'message queue', 'CLI tool',
              'test fixture', 'deployment script', 'ETL job', 'webhook handler', 'plugin system']


def generate(prompt_tpl, targets, user_msg, temperature):
    out = []
    for t in targets:
        print(f"Generating {t['count']}: {t['condition'][:70]}...")
        for i in tqdm(range(t["count"]), leave=False):
            try:
                r = client.chat.completions.create(
                    model="gpt-4.1-mini", temperature=temperature, max_tokens=500,
                    response_format={"type": "json_object"},
                    messages=[{"role": "system", "content": prompt_tpl.format(condition=t["condition"])},
                              {"role": "user", "content": user_msg(i)}])
                res = json.loads(r.choices[0].message.content)
                if "prompt" in res and all(k in res and res[k] in [0, 1] for k in ["func", "param", "dep", "ctx"]):
                    out.append(res)
            except Exception as e:
                print("  Error:", e)
            time.sleep(0.35)
    return out


if __name__ == "__main__":
    argparse.ArgumentParser().parse_args()
    r1 = generate(PROMPT_R1, TARGETS_R1,
                  lambda i: f"Generate sample #{i+1}. Make it unique and different from typical examples. Domain hint: {DOMAINS_R1[i % 10]}", 0.9)
    r2 = generate(PROMPT_R2, TARGETS_R2,
                  lambda i: f"Sample #{i+1}. Domain: {DOMAINS_R2[i % len(DOMAINS_R2)]}. Make it unique.", 0.95)
    json.dump(r1, open("data/augmented_samples.json", "w"), indent=2)
    json.dump(r2, open("data/augmented_dep_extra.json", "w"), indent=2)
    json.dump(r1 + r2, open("data/augmented_all_combined.json", "w"), indent=2)
    print(f"Total augmented: {len(r1)} + {len(r2)} = {len(r1) + len(r2)}")
