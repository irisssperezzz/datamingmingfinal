"""
predictor.py - everything the prototype does with the trained models.

The web server (app.py) only handles HTTP. All the data-mining logic lives here:
  1. load the two saved XGBoost pipelines (trained in model/dropout_fairness_model.ipynb),
  2. predict dropout risk for one student or for a whole CSV file,
  3. explain one prediction (which inputs pushed the risk up or down),
  4. mark which equity groups a student belongs to (Debtor, Tuition unpaid,
     Non-scholar, Mature), the same four groups studied in RQ2-RQ4,
  5. if the uploaded file has the real outcome (Target), score the model overall
     and per group, so the panel can see accuracy AND fairness on unseen data.

A saved "pipeline" = preprocessing (one-hot encoding + scaling) + the XGBoost model,
so we can pass raw columns exactly as they appear in the dataset.
"""
import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
SAMPLE_FILE = BASE_DIR / "sample_data" / "unseen_demo_data.csv"

THRESHOLD = 0.5  # same cut-off used in the paper: risk >= 50% means "flag this student"
MAX_ROWS = 20000

PHASES = {
    "P0_enrollment": {"label": "At enrollment"},
    "P1_after_sem1": {"label": "After Semester 1"},
}

# Same nominal (category-code) columns as the notebook.
NOMINAL = ["Marital status", "Application mode", "Course", "Previous qualification", "Nacionality",
           "Mother's qualification", "Father's qualification", "Mother's occupation",
           "Father's occupation"]

GROUPS = {
    "Debtor": "Debtor",
    "Tuition_unpaid": "Tuition unpaid",
    "No_scholarship": "Non-scholar",
    "Mature": "Age 25 or older",
}


class InputError(ValueError):
    """Raised for problems the user can fix (missing column, bad number...)."""


# ---------------------------------------------------------------- loading
FEATURES = json.loads((MODEL_DIR / "feature_lists.json").read_text(encoding="utf-8"))
META = json.loads((MODEL_DIR / "field_meta.json").read_text(encoding="utf-8"))


def _load_model(phase):
    """
    Rebuild the notebook's pipeline from two portable files (made by tools/export_models.py):
      pre_<phase>.joblib  preprocessing (scikit-learn only)
      xgb_<phase>.json    XGBoost model in XGBoost's own JSON format
    We avoid loading a pickled XGBoost model because that can fail across computers.
    """
    clf = XGBClassifier()
    clf.load_model(MODEL_DIR / f"xgb_{phase}.json")
    pre = joblib.load(MODEL_DIR / f"pre_{phase}.joblib")
    return Pipeline([("pre", pre), ("model", clf)])


MODELS = {ph: _load_model(ph) for ph in PHASES}
_META_BY_NAME = {f["name"]: f for f in META["fields"]}


def summary():
    p = MODEL_DIR / "results_summary.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


# ---------------------------------------------------------------- helpers
def check_phase(phase):
    if phase not in PHASES:
        raise InputError(f"Unknown phase '{phase}'. Use one of: {', '.join(PHASES)}")
    return FEATURES[phase]


def to_frame(rows, phase):
    """Keep the model's columns, in order, as numbers. Errors name the bad column."""
    feats = check_phase(phase)
    df = pd.DataFrame(rows)
    missing = [c for c in feats if c not in df.columns]
    if missing:
        raise InputError("Missing column(s) for this phase: " + "; ".join(missing))
    X = df[feats].copy()
    for c in feats:
        num = pd.to_numeric(X[c], errors="coerce")
        bad = num.isna()
        if bad.any():
            first = int(np.flatnonzero(bad.values)[0]) + 1
            raise InputError(f"Column '{c}' has an empty or non-numeric value (row {first}).")
        X[c] = num
    return X


def group_flags(X):
    """1 = student belongs to the disadvantaged side of each equity attribute."""
    return pd.DataFrame({
        "Debtor": (X["Debtor"] == 1).astype(int),
        "Tuition_unpaid": (X["Tuition fees up to date"] == 0).astype(int),
        "No_scholarship": (X["Scholarship holder"] == 0).astype(int),
        "Mature": (X["Age at enrollment"] >= 25).astype(int),
    }, index=X.index)


def _display_value(name, value):
    f = _META_BY_NAME.get(name)
    if f and f["type"] == "select":
        for o in f["options"]:
            if o["value"] == int(value):
                return o["label"]
        return f"Code {int(value)}"
    v = float(value)
    return str(int(v)) if v.is_integer() else f"{v:.2f}"


def explain(pipe, X_one, top=6):
    """
    Per-feature contributions for ONE student, using XGBoost's built-in TreeSHAP
    (pred_contribs=True). This is the same idea as the SHAP analysis in RQ3, but
    without needing the shap package.

    Contributions are in log-odds: positive = pushes risk up, negative = pushes risk down.
    One-hot columns (e.g. Course_9254) are added back into their original feature (Course).
    """
    pre, model = pipe.named_steps["pre"], pipe.named_steps["model"]
    Xt = pre.transform(X_one)
    contrib = model.get_booster().predict(xgb.DMatrix(Xt), pred_contribs=True)[0]
    names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
    totals = {}
    for n, v in zip(names, contrib[:-1]):  # last value is the bias (average prediction)
        base = next((nom for nom in NOMINAL if n.startswith(nom + "_")), n)
        totals[base] = totals.get(base, 0.0) + float(v)
    ranked = sorted(totals.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top]
    row = X_one.iloc[0]
    return [{"feature": k, "value": _display_value(k, row[k]), "effect": round(v, 4),
             "direction": "raises risk" if v > 0 else "lowers risk"} for k, v in ranked]


# ---------------------------------------------------------------- single student
def predict_one(values, phase):
    X = to_frame([values], phase)
    pipe = MODELS[phase]
    prob = float(pipe.predict_proba(X)[:, 1][0])
    g = group_flags(X).iloc[0]
    return {
        "phase": phase,
        "phase_label": PHASES[phase]["label"],
        "probability": round(prob, 4),
        "flagged": prob >= THRESHOLD,
        "threshold": THRESHOLD,
        "groups": [GROUPS[k] for k in GROUPS if g[k] == 1],
        "factors": explain(pipe, X),
    }


# ---------------------------------------------------------------- batch file
def read_csv_bytes(raw):
    """Accept the original ';' file or a normal ',' CSV. Strips hidden characters in headers."""
    text = raw.decode("utf-8-sig", errors="replace")
    first = text.splitlines()[0] if text else ""
    sep = ";" if first.count(";") > first.count(",") else ","
    df = pd.read_csv(io.StringIO(text), sep=sep)
    df.columns = [str(c).strip() for c in df.columns]
    if df.empty:
        raise InputError("The file has no rows.")
    if len(df) > MAX_ROWS:
        raise InputError(f"The file has {len(df)} rows; the limit is {MAX_ROWS}.")
    return df


def _actual_labels(df):
    """Real outcome if present: Target column ('Dropout' / 'Graduate' / 'Enrolled')."""
    if "Target" not in df.columns:
        return None
    t = df["Target"].astype(str).str.strip()
    if t.isin(["Dropout", "Graduate", "Enrolled"]).all():
        return (t == "Dropout").astype(int).values
    if t.isin(["0", "1"]).all():
        return t.astype(int).values
    raise InputError("Column 'Target' must contain Dropout/Graduate/Enrolled or 0/1.")


def _rates(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)),
        "actual_dropouts": int(tp + fn),
        "recall": round(tp / (tp + fn), 3) if (tp + fn) else None,  # caught / all real dropouts
        "fpr": round(fp / (fp + tn), 3) if (fp + tn) else None,     # wrongly flagged / all non-dropouts
    }


def predict_batch(df, phase):
    X = to_frame(df, phase)
    pipe = MODELS[phase]
    prob = pipe.predict_proba(X)[:, 1]
    pred = (prob >= THRESHOLD).astype(int)
    G = group_flags(X)
    y = _actual_labels(df)

    rows = []
    for i in range(len(X)):
        r = {"row": i + 1, "probability": round(float(prob[i]), 4), "flagged": bool(pred[i]),
             "groups": [GROUPS[k] for k in GROUPS if G.iloc[i][k] == 1]}
        if y is not None:
            r["actual"] = "Dropout" if y[i] == 1 else "Not dropout"
            r["correct"] = bool(y[i] == pred[i])
        rows.append(r)

    out = {"phase": phase, "phase_label": PHASES[phase]["label"], "threshold": THRESHOLD,
           "n": int(len(X)), "n_flagged": int(pred.sum()), "rows": rows, "evaluation": None}

    if y is not None:
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        ev = {
            "accuracy": round(accuracy_score(y, pred), 3),
            "precision": round(precision_score(y, pred, zero_division=0), 3),
            "recall": round(recall_score(y, pred, zero_division=0), 3),
            "f1": round(f1_score(y, pred, zero_division=0), 3),
            "roc_auc": round(roc_auc_score(y, prob), 3) if len(set(y)) > 1 else None,
            "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            "by_group": [],
        }
        for key, label in GROUPS.items():
            a = G[key].values
            if a.sum() == 0 or (a == 0).sum() == 0:
                continue
            r1, r0 = _rates(y[a == 1], pred[a == 1]), _rates(y[a == 0], pred[a == 0])
            ev["by_group"].append({
                "attribute": label, "in_group": r1, "others": r0,
                # Equal Opportunity Difference: recall(group) - recall(others). 0 = fair.
                "eod": round(r1["recall"] - r0["recall"], 3)
                if r1["recall"] is not None and r0["recall"] is not None else None,
                "fpr_diff": round(r1["fpr"] - r0["fpr"], 3)
                if r1["fpr"] is not None and r0["fpr"] is not None else None,
                # With fewer than 5 real dropouts (or non-dropouts) on a side, one student
                # changes the rate by 20+ points, so the gap is not trustworthy.
                "unstable": min(r1["actual_dropouts"], r0["actual_dropouts"],
                                r1["n"] - r1["actual_dropouts"], r0["n"] - r0["actual_dropouts"]) < 5,
            })
        out["evaluation"] = ev
    return out


# ---------------------------------------------------------------- sample students
def samples():
    """The 50 held-out students: never used in training or testing (notebook Section 3.1)."""
    if not SAMPLE_FILE.exists():
        return []
    df = pd.read_csv(SAMPLE_FILE)
    df.columns = [c.strip() for c in df.columns]
    feats = FEATURES["P1_after_sem1"]
    out = []
    for i, r in df.iterrows():
        out.append({"id": i + 1, "actual": r.get("Target"),
                    "values": {c: (float(r[c]) if not float(r[c]).is_integer() else int(r[c])) for c in feats}})
    return out
