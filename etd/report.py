"""Excel report of flagged consumers."""
from __future__ import annotations

import io

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

COLUMNS = {
    "risk_score": "Risk score", "risk_band": "Suspicion", "use_group": "Use group", "avg_kwh": "Average kWh / month",
    "highest_kwh": "Highest month (kWh)", "lowest_kwh": "Lowest month (kWh)", "zero_months": "Zero months",
    "sudden_drops": "Sudden drops", "biggest_drop_pct": "Largest drop", "biggest_drop_month": "Drop month",
    "summer_kwh": "Summer avg (kWh)", "winter_kwh": "Winter avg (kWh)", "months_seen": "Months of data",
    "reasons": "What stands out",
}
NOTE = ("Scores rank consumers for inspection. A high score is a reason to check a connection, "
        "not proof that electricity was stolen.")
FILL = {"High": "F9D6D5", "Medium": "FDEBC8"}


def _safe(text):
    """Stop spreadsheet programs from running an uploaded consumer ID as a formula."""
    return "'" + text if isinstance(text, str) and text[:1] in "=+-@\t\r" else text


def report_table(scored: pd.DataFrame) -> pd.DataFrame:
    t = scored[list(COLUMNS)].rename(columns=COLUMNS).round(3)
    t.insert(0, "Consumer ID", [_safe(str(i)) for i in scored.index])
    t["Use group"] = t["Use group"].astype(object)
    return t.reset_index(drop=True)


def excel_report(flagged: pd.DataFrame, scored: pd.DataFrame, source: str, model: str) -> bytes:
    counts = scored.risk_band.value_counts()
    summary = pd.DataFrame(
        [("Source", _safe(source)), ("Model", model), ("Consumers checked", len(scored))]
        + [(f"{b} suspicion", int(counts.get(b, 0))) for b in ("High", "Medium", "Low")]
        + [("No recorded use (check connection)", int(counts.get("No recorded use", 0))),
           ("Not enough data", int(counts.get("Not enough data", 0))), ("Consumers in this report", len(flagged)),
           ("How to read this", NOTE)], columns=["Item", "Value"])
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        summary.to_excel(xw, sheet_name="Summary", index=False)
        report_table(flagged).to_excel(xw, sheet_name="Consumers to inspect", index=False)
        for ws in xw.book.worksheets:
            ws.freeze_panes = "B2"
            for cell in ws[1]:
                cell.font, cell.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="1B64BE")
                cell.alignment = Alignment(wrap_text=True, vertical="center")
            for i, col in enumerate(ws.columns, 1):
                longest = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[get_column_letter(i)].width = min(max(12, longest + 2), 60)
        ws = xw.book["Summary"]
        ws.column_dimensions["B"].width = 60
        for row in ws.iter_rows(min_row=2, min_col=2, max_col=2):
            row[0].alignment = Alignment(wrap_text=True, horizontal="left", vertical="top")
        ws = xw.book["Consumers to inspect"]
        ws.auto_filter.ref = ws.dimensions
        head = [c.value for c in ws[1]]
        band, drop = head.index("Suspicion"), head.index("Largest drop")
        for row in ws.iter_rows(min_row=2):
            if row[band].value in FILL:
                row[band].fill = PatternFill("solid", fgColor=FILL[row[band].value])
            row[drop].number_format = "0%"
            row[len(head) - 1].alignment = Alignment(wrap_text=True, vertical="top")
    return buf.getvalue()
