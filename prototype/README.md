# Student Dropout Early Warning: Prototype

A small web app that uses our trained models (from `../model/dropout_fairness_model.ipynb`) to
predict whether a student is at risk of dropping out, explain why, and check fairness across
the four equity groups from our study (Debtor, Tuition unpaid, Non-scholar, Age 25+).

## How to run

**Windows (easiest):** double-click `run.bat`.
The first time, it creates a `.venv` folder and installs the packages (needs internet, about 2 to 5 minutes).
After that it starts in a few seconds and works offline. Your browser opens at http://127.0.0.1:5000
(if the page is blank, wait a second and refresh). Close the black window to stop the server.

**Manual (any OS):**
```
python -m venv .venv
.venv\Scripts\activate        (Windows)   or   source .venv/bin/activate   (Mac/Linux)
pip install -r requirements.txt
python app.py
```
Requires **Python 3.11 or newer**. Run it once at home before the defense so the forum day is offline-safe.

## How it is used (3 screens)

| Screen | Input | Output | Research question it shows |
|---|---|---|---|
| **One student** | Type values in the form, or load one of the 50 unseen students and edit it ("what if" tests) | Dropout risk %, flagged or not, equity groups, the top inputs that raised or lowered the risk | RQ1 (two phases), RQ3 (explanation) |
| **Upload a file** | A CSV of many students (same columns as the dataset) | Risk for every student, downloadable CSV. If the file has `Target`, also accuracy, precision, recall, F1, ROC-AUC, confusion matrix, and recall/false-alarm rate per equity group | RQ1, RQ2 (fairness on unseen data) |
| **About the model** | none | What the model uses, its unseen-data score, limitations | Context for the panel |

## Forum demo script (about 3 minutes)

1. **Upload a file** → choose `sample_data/unseen_demo_data.csv` → Run. Say: "These 50 students were removed before training and testing, so the model has never seen them." Point at the scores and the per-group table.
2. **Upload a file** again with `sample_data/new_students_no_target.csv` (same students, real outcome removed). This is how a school would really use it: no answer key, only predictions.
3. **One student** → load an unseen student → Predict → read the top reasons.
   Then change one value (e.g., `Curricular units 1st sem (approved)` from 0 to 6, or `Tuition fees up to date` from No to Yes) and Predict again to show how the risk changes.
4. Switch phase to **At enrollment** and show that the risk is less certain without grades (RQ1).

## Files

```
prototype/
  app.py              Flask web server (routes only)
  predictor.py        loading models, prediction, SHAP explanation, fairness metrics
  requirements.txt    package versions (pinned to the notebook's versions)
  run.bat             one-click start on Windows
  models/             copies of the saved pipelines + feature lists + form field descriptions
  sample_data/        unseen_demo_data.csv (with Target) and new_students_no_target.csv
  static/             index.html, style.css, app.js (vanilla HTML/CSS/JS, no frameworks)
  tools/build_meta.py rebuilds models/field_meta.json from ../data.csv
```

The models are stored in a portable format: `pre_<phase>.joblib` (preprocessing) plus
`xgb_<phase>.json` (XGBoost's own JSON format). A pickled XGBoost model failed to load on Windows
("input stream corrupted"), and XGBoost recommends JSON for moving models between computers.
The original pickled files are kept in `old_pickled_models/` for reference only.

If you retrain the notebook, run `python tools/export_models.py` (it reads `../model/saved_models/`,
writes the portable files, and checks the predictions are identical), then copy
`../model/results/results_summary.json` into `models/`.

## Notes for the paper (Methods → prototype development)

- Backend: Python 3 + Flask, serving the saved scikit-learn/XGBoost pipelines through a small JSON API.
- Frontend: plain HTML, CSS and JavaScript.
- Explanations: per-student SHAP values computed with XGBoost's built-in TreeSHAP (`pred_contribs=True`).
- Decision threshold: 0.5, the same as in the paper.
- The code labels in the form (course names, application modes, etc.) come from the UCI variable table;
  double-check them against https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success.
  Parent qualification and occupation are shown as codes only.
