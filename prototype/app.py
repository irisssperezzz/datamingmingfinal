"""
app.py - small Flask web server for the dropout early-warning prototype.

Start it:   python app.py      then open  http://127.0.0.1:5000

Routes
  GET  /               the web page (static/index.html)
  GET  /api/meta       form fields, phases, threshold
  GET  /api/samples    the 50 unseen demo students (to pre-fill the form)
  GET  /api/summary    key numbers from the notebook (results_summary.json)
  POST /api/predict    one student   -> risk, flag, groups, top factors
  POST /api/batch      a CSV file    -> risk for every row (+ scores if Target is present)
"""
from flask import Flask, jsonify, request, send_from_directory

import predictor as P

app = Flask(__name__, static_folder="static", static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB upload limit


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/meta")
def meta():
    return jsonify({
        "fields": P.META["fields"],
        "phases": [{"id": k, "label": v["label"], "features": P.FEATURES[k]} for k, v in P.PHASES.items()],
        "threshold": P.THRESHOLD,
    })


@app.get("/api/samples")
def samples():
    return jsonify(P.samples())


@app.get("/api/summary")
def summary():
    return jsonify(P.summary())


@app.post("/api/predict")
def predict():
    body = request.get_json(silent=True) or {}
    try:
        return jsonify(P.predict_one(body.get("values", {}), body.get("phase", "P1_after_sem1")))
    except P.InputError as e:
        return jsonify({"error": str(e)}), 400


@app.post("/api/batch")
def batch():
    f = request.files.get("file")
    if f is None or f.filename == "":
        return jsonify({"error": "Choose a CSV file first."}), 400
    try:
        df = P.read_csv_bytes(f.read())
        return jsonify(P.predict_batch(df, request.form.get("phase", "P1_after_sem1")))
    except P.InputError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:  # unreadable file etc.
        return jsonify({"error": f"Could not read the file: {e}"}), 400


if __name__ == "__main__":
    print("Open http://127.0.0.1:5000 in your browser. Press Ctrl+C to stop.")
    app.run(host="127.0.0.1", port=5000, debug=False)
