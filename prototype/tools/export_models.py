"""
Converts the notebook's saved pipelines into a portable format.

Why: a pickled XGBoost model (inside a .joblib file) can fail to load on another
computer or operating system ("input stream corrupted"). XGBoost recommends saving
the model in its own JSON format instead, which works on Windows, Mac and Linux.

For each phase this writes, into models/:
  pre_<phase>.joblib   the preprocessing step (one-hot encoder + scaler, pure scikit-learn)
  xgb_<phase>.json     the XGBoost model in XGBoost's portable JSON format
and checks that the rebuilt pipeline gives exactly the same predictions.

Run from the prototype folder (only needed after retraining the notebook):
    python tools/export_models.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT.parent / "model" / "saved_models"
OUT = ROOT / "models"
PHASES = ["P0_enrollment", "P1_after_sem1"]


def main():
    import json
    feats = json.loads((SRC / "feature_lists.json").read_text())
    sample = pd.read_csv(ROOT / "sample_data" / "unseen_demo_data.csv")
    for ph in PHASES:
        pipe = joblib.load(SRC / f"xgb_{ph}.joblib")
        joblib.dump(pipe.named_steps["pre"], OUT / f"pre_{ph}.joblib")
        pipe.named_steps["model"].save_model(OUT / f"xgb_{ph}.json")

        clf = XGBClassifier()
        clf.load_model(OUT / f"xgb_{ph}.json")
        rebuilt = Pipeline([("pre", joblib.load(OUT / f"pre_{ph}.joblib")), ("model", clf)])
        X = sample[feats[ph]]
        diff = np.abs(pipe.predict_proba(X)[:, 1] - rebuilt.predict_proba(X)[:, 1]).max()
        print(f"{ph}: exported, max difference in predicted risk = {diff:.2e}")
        assert diff < 1e-6, "rebuilt model does not match"


if __name__ == "__main__":
    main()
