"""Blinded human-check sheets for the 100 human-check prompts, with the FROZEN v3.2 rules.

Why: the first human check (verified_runs/human_check_v1_sheets) used the short v1 one-line definitions,
while the test labels come from the v3.2 rules. This second check gives two NEW annotators exactly the v3.2
rules the models used, so human-human and human-model agreement are measured on the same definitions.

Same 100 prompts as the first check (data/stage1_relabel_human100_ids.csv). Shown: item id and prompt text only.
Not shown: benchmark, prompt_id, model labels, old labels, first-check labels. Both annotators get the same
shuffled order (seed 7). The item -> prompt map is written next to the sheets and is NOT sent to annotators.

    python experiments/stage1_relabel/make_human_check_v32.py
    -> outputs/stage1_relabel_v3_2/human_check_v32/human_check_v32_annotator_{A,B}.xlsx + item_map.csv
"""
import hashlib
import os

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "outputs", "stage1_relabel_v3_2", "human_check_v32")
RULES = os.path.join(HERE, "rules_v3_2_FROZEN.txt")
TYPES = ["func", "param", "dep", "ctx"]
NAMES = {"func": "Functional", "param": "Parametric", "dep": "Dependency", "ctx": "Contextual"}


def frozen_rules():
    raw = open(RULES, "rb").read()
    want = open(RULES.replace(".txt", ".sha256")).read().split()[0]
    assert hashlib.sha256(raw).hexdigest() == want, "rules_v3_2_FROZEN.txt changed"
    text = raw.decode("utf-8")
    text = text.split("Respond with ONLY one JSON object")[0].rstrip()          # model output format, not for humans
    return text.replace("You are annotating", "You are annotating", 1)


def main():
    ids = pd.read_csv(os.path.join(ROOT, "data", "stage1_relabel_human100_ids.csv"))
    P = pd.read_csv(os.path.join(ROOT, "outputs", "stage1_relabel_v3_2", "prompts.csv"))[["prompt_id", "prompt"]]
    items = ids.merge(P, on="prompt_id", how="left")
    assert len(items) == 100 and items.prompt.notna().all() and items.prompt_id.is_unique
    items = items.sample(frac=1, random_state=7).reset_index(drop=True)
    items.insert(0, "item", [f"H{i:03d}" for i in range(1, 101)])
    os.makedirs(OUT, exist_ok=True)
    items[["item", "prompt_id", "source"]].to_csv(os.path.join(OUT, "item_map_DO_NOT_SEND.csv"), index=False, lineterminator="\n")
    rules = frozen_rules()
    head = Font(bold=True, color="FFFFFF")
    fill = PatternFill("solid", fgColor="305496")
    wrap = Alignment(wrap_text=True, vertical="top")
    for who in ("A", "B"):
        wb = Workbook()
        ws = wb.active
        ws.title = "how_to"
        steps = [
            f"Human check (v3.2 rules), annotator {who}: 100 code-generation prompts (H001-H100).",
            "1. Read the 'rules' sheet carefully first. These are exactly the rules the AI annotators were given.",
            "   Pay special attention to the 'Boundary between dep and ctx' paragraph and the 'Issue reports' section at the end:",
            "   some prompts are GitHub-style issue reports about a large project, and they have their own instructions there.",
            "2. In the 'labels' sheet, read ONLY the prompt text. For each of the 4 types enter 1 (present) or 0 (absent).",
            "3. Apply the core test separately for each type. A prompt can have several types, or none.",
            "4. Optional but helpful: a few words in 'why' for each 1 (e.g. 'dep: which validator to call?').",
            "5. Work alone. Do not look up the original project or ticket, do not use an AI tool, and do not discuss items",
            "   with the other annotator until both sheets are finished.",
            "6. No blank cells in the 4 label columns. Save the file with the same name and send it back.",
            "Expected time: about 2-3 hours (some issue reports are long). You can save and continue later.",
        ]
        for r, s in enumerate(steps, 1):
            ws.cell(r, 1, s).alignment = wrap
        ws.column_dimensions["A"].width = 125
        ws["A1"].font = Font(bold=True, size=13)

        wr = wb.create_sheet("rules")
        for r, line in enumerate(rules.splitlines(), 1):
            c = wr.cell(r, 1, line)
            c.alignment = wrap
            if line[:2] in ("1.", "2.", "3.", "4.") or line.startswith(("Core test", "Boundary", "Issue reports")):
                c.font = Font(bold=True)
        wr.column_dimensions["A"].width = 140

        wl = wb.create_sheet("labels")
        cols = ["item", "prompt"] + [f"{t} ({NAMES[t]})" for t in TYPES] + ["why"]
        for j, h in enumerate(cols, 1):
            c = wl.cell(1, j, h)
            c.font, c.fill, c.alignment = head, fill, Alignment(wrap_text=True, vertical="center")
        dv = DataValidation(type="list", formula1='"0,1"', allow_blank=True, showErrorMessage=True,
                            errorTitle="0 or 1", error="Enter 0 (absent) or 1 (present).")
        wl.add_data_validation(dv)
        for r, row in enumerate(items.itertuples(), 2):
            wl.cell(r, 1, row.item).alignment = wrap
            wl.cell(r, 2, row.prompt.strip()).alignment = wrap
            for j in range(3, 7):
                c = wl.cell(r, j)
                c.alignment = Alignment(horizontal="center", vertical="top")
                dv.add(c.coordinate)
            wl.cell(r, 7).alignment = wrap
            wl.row_dimensions[r].height = min(409, 15 * (1 + len(row.prompt) // 95 + row.prompt.count("\n")))
        for col, w in zip("ABCDEFG", (7, 95, 13, 13, 13, 13, 40)):
            wl.column_dimensions[col].width = w
        wl.freeze_panes = "C2"
        wb.active = 0
        path = os.path.join(OUT, f"human_check_v32_annotator_{who}.xlsx")
        wb.save(path)
        print("wrote", path)


if __name__ == "__main__":
    main()
