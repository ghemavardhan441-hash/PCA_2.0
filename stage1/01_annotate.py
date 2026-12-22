"""Step 0 (optional): label the 798 prompts with an LLM. NOT needed to reproduce results --
the labels are stored in annotations_LABELED.xlsx. Labels were produced with gpt-4o-mini (temperature 0).
Set OPENAI_API_KEY in your environment; never put a key in this file."""
import os, json, time, argparse
import pandas as pd
from tqdm import tqdm
from openai import OpenAI

SYSTEM_PROMPT = """You are an expert code-generation researcher specializing in Chain-of-Thought quality analysis. You are annotating code generation prompts for ambiguity types based on the taxonomy from Zhang et al. (2026).

Given a code generation prompt (and optionally its CoT steps, generated code, and analysis), classify whether EACH of the following 4 ambiguity types is present in the PROMPT (not in the code or steps):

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


def annotate_sample(client, prompt_text, steps_text=None, code_text=None, analyze_text=None, max_retries=3):
    user_content = f"## Code Generation Prompt:\n{prompt_text}"
    if steps_text and str(steps_text) != "nan":
        user_content += f"\n\n## CoT Steps (for context only):\n{str(steps_text)[:1000]}"
    if code_text and str(code_text) != "nan":
        user_content += f"\n\n## Generated Code (for context only):\n{str(code_text)[:1000]}"
    if analyze_text and str(analyze_text) != "nan":
        user_content += f"\n\n## Analysis (for context only):\n{str(analyze_text)[:500]}"
    for attempt in range(max_retries):
        try:
            r = client.chat.completions.create(
                model="gpt-4o-mini", temperature=0.0, max_tokens=100,
                response_format={"type": "json_object"},
                messages=[{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": user_content}])
            result = json.loads(r.choices[0].message.content)
            for key in ["func", "param", "dep", "ctx"]:
                if key not in result or result[key] not in [0, 1]:
                    raise ValueError(f"Invalid response: {result}")
            return result
        except Exception as e:
            print(f"  Attempt {attempt+1} failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
    return {"func": 0, "param": 0, "dep": 0, "ctx": 0}  # original behaviour on repeated failure


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/annotations_draft_RELABELED.xlsx")
    ap.add_argument("--output", default="data/annotations_LABELED.xlsx")
    ap.add_argument("--checkpoint", default="annotations_checkpoint.json")
    a = ap.parse_args()
    client = OpenAI()  # reads OPENAI_API_KEY from the environment
    df = pd.read_excel(a.input, engine="openpyxl")
    ann = json.load(open(a.checkpoint)) if os.path.exists(a.checkpoint) else {}
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Annotating"):
        if str(idx) in ann:
            continue
        ann[str(idx)] = annotate_sample(client, str(row["prompt"]), row.get("steps"), row.get("code"), row.get("analyze"))
        if (idx + 1) % 50 == 0:
            json.dump(ann, open(a.checkpoint, "w"))
        time.sleep(0.35)
    json.dump(ann, open(a.checkpoint, "w"))
    for col, key in zip(["func_label", "param_label", "dep_label", "ctx_label"], ["func", "param", "dep", "ctx"]):
        df[col] = [ann.get(str(i), {"func": 0, "param": 0, "dep": 0, "ctx": 0})[key] for i in range(len(df))]
    df.to_excel(a.output, index=False, engine="openpyxl")
    print("Saved", a.output)
