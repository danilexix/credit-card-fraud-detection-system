"""
app.py

Local web dashboard for the hybrid fraud alert detection system.
Run with: python3 app.py
Then open http://127.0.0.1:5000 in your browser.

Flow:
  1. Upload a "training" CSV (historical labeled transactions) -> trains
     the rule+ML hybrid model, shows evaluation metrics.
  2. Upload a "transactions to check" CSV -> scores every row, shows
     alerts in the dashboard, lets you download the full results.

Both files just need these columns (matches the real Kaggle
kartik2112/fraud-detection dataset):
  trans_date_trans_time, cc_num, merchant, category, amt,
  lat, long, merch_lat, merch_long, is_fraud
"""

import os
import traceback

import pandas as pd
from flask import Flask, request, jsonify, render_template, send_from_directory

from pipeline import train, detect, validate_columns

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# in-memory state for the current session (single-user local tool, kept simple)
STATE = {"model": None, "feature_columns": None, "metrics": None}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/train", methods=["POST"])
def api_train():
    file = request.files.get("train_file")
    if not file or file.filename == "":
        return jsonify({"error": "No training file selected."}), 400

    print(f"[app] received training file: {file.filename}", flush=True)
    path = os.path.join(UPLOAD_DIR, "train_" + file.filename)
    file.save(path)

    try:
        df = pd.read_csv(path)
        print(f"[app] loaded CSV with {len(df):,} rows", flush=True)
    except Exception as e:
        print(f"[app] failed to read CSV: {e}", flush=True)
        return jsonify({"error": f"Could not read CSV: {e}"}), 400

    missing = validate_columns(df)
    if missing:
        return jsonify({
            "error": "The file is missing required columns: " + ", ".join(missing),
            "missing_columns": missing,
        }), 400

    try:
        model, feature_columns, metrics = train(df)
    except Exception:
        return jsonify({"error": "Training failed.", "trace": traceback.format_exc()}), 500

    STATE["model"] = model
    STATE["feature_columns"] = feature_columns
    STATE["metrics"] = metrics

    return jsonify({"ok": True, "metrics": metrics})


@app.route("/api/detect", methods=["POST"])
def api_detect():
    if STATE["model"] is None:
        return jsonify({"error": "Train a model first before running detection."}), 400

    file = request.files.get("test_file")
    if not file or file.filename == "":
        return jsonify({"error": "No transactions file selected."}), 400

    print(f"[app] received transactions file: {file.filename}", flush=True)
    path = os.path.join(UPLOAD_DIR, "test_" + file.filename)
    file.save(path)

    try:
        df = pd.read_csv(path)
        print(f"[app] loaded CSV with {len(df):,} rows", flush=True)
    except Exception as e:
        print(f"[app] failed to read CSV: {e}", flush=True)
        return jsonify({"error": f"Could not read CSV: {e}"}), 400

    missing = [c for c in validate_columns(df) if c != "is_fraud"]  # is_fraud optional at detect time
    if missing:
        return jsonify({
            "error": "The file is missing required columns: " + ", ".join(missing),
            "missing_columns": missing,
        }), 400

    if "is_fraud" not in df.columns:
        df["is_fraud"] = 0  # unknown ground truth; kept for display only

    try:
        scored = detect(df, STATE["model"], STATE["feature_columns"])
    except Exception:
        return jsonify({"error": "Detection failed.", "trace": traceback.format_exc()}), 500

    out_path = os.path.join(OUTPUT_DIR, "alerts.csv")
    out_cols = ["trans_num", "cc_num", "trans_date_trans_time", "amt", "category",
                "rule_score", "triggered_rules", "ml_probability", "final_risk_score",
                "alert", "is_fraud"]
    out_cols = [c for c in out_cols if c in scored.columns]
    scored[out_cols].to_csv(out_path, index=False)

    alerts = scored[scored["alert"]].sort_values("final_risk_score", ascending=False)
    preview_cols = [c for c in out_cols if c != "cc_num"]
    alerts_preview = alerts[preview_cols].head(100).to_dict(orient="records")

    return jsonify({
        "ok": True,
        "total_scored": int(len(scored)),
        "total_alerts": int(len(alerts)),
        "alerts": alerts_preview,
        "download_url": "/download/alerts.csv",
    })


@app.route("/download/<path:filename>")
def download(filename):
    return send_from_directory(OUTPUT_DIR, filename, as_attachment=True)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
