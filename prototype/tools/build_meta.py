"""
Builds models/field_meta.json, the description of every input field the web form shows.

Run once (already done):  python tools/build_meta.py
It reads ../data.csv (the full UCI dataset) only to get, for each column:
  - the allowed codes (for coded/categorical columns),
  - the min and max (for numeric columns),
  - a sensible default (most common code, or the median).
No model training happens here.
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "data.csv"
OUT = ROOT / "models" / "field_meta.json"

# Code labels from the UCI variable table (Realinho et al., 2022).
# Verify against: https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success
LABELS = {
    "Marital status": {1: "Single", 2: "Married", 3: "Widower", 4: "Divorced",
                       5: "Facto union", 6: "Legally separated"},
    "Course": {33: "Biofuel Production Technologies", 171: "Animation and Multimedia Design",
               8014: "Social Service (evening)", 9003: "Agronomy", 9070: "Communication Design",
               9085: "Veterinary Nursing", 9119: "Informatics Engineering", 9130: "Equinculture",
               9147: "Management", 9238: "Social Service", 9254: "Tourism", 9500: "Nursing",
               9556: "Oral Hygiene", 9670: "Advertising and Marketing Management",
               9773: "Journalism and Communication", 9853: "Basic Education",
               9991: "Management (evening)"},
    "Application mode": {1: "1st phase, general contingent", 2: "Ordinance No. 612/93",
                         5: "1st phase, special contingent (Azores)",
                         7: "Holders of other higher courses", 10: "Ordinance No. 854-B/99",
                         15: "International student (bachelor)",
                         16: "1st phase, special contingent (Madeira)",
                         17: "2nd phase, general contingent", 18: "3rd phase, general contingent",
                         26: "Ordinance No. 533-A/99, item b2 (different plan)",
                         27: "Ordinance No. 533-A/99, item b3 (other institution)",
                         39: "Over 23 years old", 42: "Transfer", 43: "Change of course",
                         44: "Technological specialization diploma holders",
                         51: "Change of institution/course", 53: "Short cycle diploma holders",
                         57: "Change of institution/course (international)"},
    "Previous qualification": {1: "Secondary education", 2: "Higher education, bachelor's",
                               3: "Higher education, degree", 4: "Higher education, master's",
                               5: "Higher education, doctorate",
                               6: "Frequency of higher education",
                               9: "12th year, not completed", 10: "11th year, not completed",
                               12: "Other, 11th year", 14: "10th year",
                               15: "10th year, not completed",
                               19: "Basic education 3rd cycle (9th-11th year)",
                               38: "Basic education 2nd cycle (6th-8th year)",
                               39: "Technological specialization course",
                               40: "Higher education, degree (1st cycle)",
                               42: "Professional higher technical course",
                               43: "Higher education, master (2nd cycle)"},
    "Nacionality": {1: "Portuguese", 2: "German", 6: "Spanish", 11: "Italian", 13: "Dutch",
                    14: "English", 17: "Lithuanian", 21: "Angolan", 22: "Cape Verdean",
                    24: "Guinean", 25: "Mozambican", 26: "Santomean", 32: "Turkish",
                    41: "Brazilian", 62: "Romanian", 100: "Moldovan", 101: "Mexican",
                    103: "Ukrainian", 105: "Russian", 108: "Cuban", 109: "Colombian"},
    "Daytime/evening attendance": {1: "Daytime", 0: "Evening"},
    "Gender": {1: "Male", 0: "Female"},
}
YES_NO = ["Displaced", "Educational special needs", "Debtor", "Tuition fees up to date",
          "Scholarship holder", "International"]
for c in YES_NO:
    LABELS[c] = {1: "Yes", 0: "No"}

# Coded columns with no labels here (too many codes): shown as "Code N".
CODE_ONLY = ["Mother's qualification", "Father's qualification",
             "Mother's occupation", "Father's occupation"]

SECTIONS = [
    ("Programme and admission", ["Course", "Daytime/evening attendance", "Application mode",
                                 "Application order", "Previous qualification",
                                 "Previous qualification (grade)", "Admission grade"]),
    ("Personal", ["Gender", "Age at enrollment", "Marital status", "Nacionality",
                  "International", "Displaced", "Educational special needs"]),
    ("Family background", CODE_ONLY),
    ("Finances", ["Debtor", "Tuition fees up to date", "Scholarship holder"]),
    ("Economy in the year of enrollment", ["Unemployment rate", "Inflation rate", "GDP"]),
    ("First semester results", [
        "Curricular units 1st sem (credited)", "Curricular units 1st sem (enrolled)",
        "Curricular units 1st sem (evaluations)", "Curricular units 1st sem (approved)",
        "Curricular units 1st sem (grade)", "Curricular units 1st sem (without evaluations)"]),
]

HELP = {
    "Application order": "0 = first choice, 9 = last choice",
    "Previous qualification (grade)": "0 to 200 scale",
    "Admission grade": "0 to 200 scale",
    "Unemployment rate": "%",
    "Inflation rate": "%",
    "GDP": "growth, %",
    "Curricular units 1st sem (grade)": "average, 0 to 20 scale",
    "Curricular units 1st sem (credited)": "units credited from earlier studies",
    "Curricular units 1st sem (without evaluations)": "units with no exam taken",
}
DECIMAL = {"Previous qualification (grade)", "Admission grade", "Unemployment rate",
           "Inflation rate", "GDP", "Curricular units 1st sem (grade)"}


def main():
    df = pd.read_csv(DATA, sep=";", encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    fields = []
    for section, cols in SECTIONS:
        for c in cols:
            s = df[c]
            f = {"name": c, "section": section, "help": HELP.get(c, "")}
            if c in LABELS or c in CODE_ONLY:
                labels = LABELS.get(c, {})
                codes = sorted(int(v) for v in s.unique())
                f["type"] = "select"
                f["options"] = [{"value": v, "label": f"{v} - {labels[v]}" if v in labels else f"Code {v}"}
                                for v in codes]
                f["default"] = int(s.mode().iloc[0])
            else:
                f["type"] = "number"
                f["min"] = float(s.min())
                f["max"] = float(s.max())
                f["step"] = 0.01 if c in DECIMAL else 1
                f["default"] = round(float(s.median()), 2)
            fields.append(f)
    OUT.write_text(json.dumps({"fields": fields}, indent=1), encoding="utf-8")
    print("Wrote", OUT, "with", len(fields), "fields")


if __name__ == "__main__":
    main()
