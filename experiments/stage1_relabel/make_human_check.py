"""Build the blinded human-check sheets for the 50 v3.1 validation prompts (V01-V50).

Two people label the same prompts independently with the exact v3.1 rules the models received
(the rules are read from SYSTEM_PROMPT_V3_1, so the wording is identical). No model labels,
sources or old labels are shown.

    python experiments/stage1_relabel/make_human_check.py
    -> outputs/stage1_relabel_v3_1/human_check/human_check_annotator_A.xlsx (and _B)
"""
import ast
import os

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "outputs", "stage1_relabel_v3_1", "human_check")
TYPES = ["func", "param", "dep", "ctx"]
NAMES = {"func": "Functional", "param": "Parametric", "dep": "Dependency", "ctx": "Contextual"}


def v31_rules():
    src = open(os.path.join(HERE, "relabel_prompt_only.py"), encoding="utf-8").read()
    i = src.index("SYSTEM_PROMPT_V3_1 = ") + len("SYSTEM_PROMPT_V3_1 = ")
    text = ast.literal_eval(src[i:src.index("\n\nDEFS = {", i)].strip())
    return text.split("Respond with ONLY one JSON object")[0].rstrip()


def main():
    m = pd.read_csv(os.path.join(HERE, "claude_chat", "validation_item_map.csv"))
    p = pd.read_csv(os.path.join(ROOT, "verified_runs", "stage1_relabel_pilot", "prompts.csv"))[["prompt_id", "prompt"]]
    items = m.merge(p, on="prompt_id", how="left")
    assert len(items) == 50 and items.prompt.notna().all()
    items = items.sort_values("item").reset_index(drop=True)
    rules = v31_rules()
    os.makedirs(OUT, exist_ok=True)
    head = Font(bold=True, color="FFFFFF")
    fill = PatternFill("solid", fgColor="305496")
    wrap = Alignment(wrap_text=True, vertical="top")
    for who in ("A", "B"):
        wb = Workbook()
        ws = wb.active
        ws.title = "how_to"
        steps = [
            f"Human check, annotator {who}: 50 code-generation prompts (V01-V50).",
            "1. Read the 'rules' sheet once. These are exactly the rules the AI models were given.",
            "2. In the 'labels' sheet, read ONLY the prompt text. For each of the 4 types enter 1 (present) or 0 (absent).",
            "3. Apply the core test separately for each type. A prompt can have several types, or none.",
            "4. Optional: a few words in 'why' for each 1 (e.g. 'dep: which validator to call?').",
            "5. Work alone. Do not look up the original project, do not use an AI tool, and do not discuss items with the other annotator until both sheets are finished.",
            "6. No blank cells in the 4 label columns. Save the file with the same name and send it back.",
            "Expected time: about 60-90 minutes.",
        ]
        for r, s in enumerate(steps, 1):
            ws.cell(r, 1, s).alignment = wrap
        ws.column_dimensions["A"].width = 120
        ws["A1"].font = Font(bold=True, size=13)

        wr = wb.create_sheet("rules")
        for r, line in enumerate(rules.splitlines(), 1):
            c = wr.cell(r, 1, line)
            c.alignment = wrap
            if line[:2] in ("1.", "2.", "3.", "4.") or line.isupper():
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
            wl.row_dimensions[r].height = min(400, 15 * (1 + len(row.prompt) // 95 + row.prompt.count("\n")))
        for col, w in zip("ABCDEFG", (7, 95, 13, 13, 13, 13, 40)):
            wl.column_dimensions[col].width = w
        wl.freeze_panes = "C2"
        wb.active = 2
        path = os.path.join(OUT, f"human_check_annotator_{who}.xlsx")
        wb.save(path)
        print("wrote", path)


if __name__ == "__main__":
    main()
