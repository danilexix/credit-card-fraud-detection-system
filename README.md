# Warden — Fraud Alert Dashboard

A local web app (no more CLI) for the hybrid fraud detection system.
You pick your own training file and transactions file from your
computer through the browser, and see alerts in a real dashboard.

## How to run

```bash
cd fraud_dashboard
pip install flask pandas numpy scikit-learn joblib
python3 app.py
```

Then open **http://127.0.0.1:5000** in your browser.

## How to use it

1. **Train the model** — click "Choose training CSV…" and select a
   labeled transactions file (must include an `is_fraud` column). Click
   "Train model". You'll see precision/recall/F1/ROC-AUC appear on the
   left once it's done.
2. **Check transactions** — click "Choose transactions CSV…" and pick
   the file you want scanned (this one doesn't need `is_fraud` — that's
   what you're trying to find out). Click "Run detection".
3. The main panel fills with the flagged transactions, each showing its
   risk score and exactly which rules triggered. Click "Download full
   results (CSV)" to get every scored transaction, not just the alerts.

A sample dataset is included at `data/sample_transactions.csv` if you
want to try the app before your real Kaggle file is ready — use it for
both training and detection.

## Required columns

Both files need these columns (matches the real Kaggle
`kartik2112/fraud-detection` dataset):

```
trans_date_trans_time, cc_num, merchant, category, amt,
lat, long, merch_lat, merch_long, is_fraud
```

(`is_fraud` is optional in the transactions-to-check file — only
needed for training.) If the app says a column is missing, open your
CSV and rename the column to match, or let me know the actual column
names and I'll adjust the code.

## Project structure

```
fraud_dashboard/
├── app.py                 # Flask backend — routes for train/detect/download
├── pipeline.py             # shared training + detection logic
├── rule_engine.py           # the explainable rule-based layer
├── generate_sample_data.py  # makes the sample CSV
├── templates/index.html      # the dashboard page
├── static/style.css           # dashboard styling
├── static/script.js            # upload handling, results rendering
├── data/sample_transactions.csv
├── uploads/                # your uploaded files land here temporarily
├── models/                  # (unused on disk — model is kept in memory per run)
└── output/alerts.csv         # full scored results after each detection run
```

## Notes

- The model is trained fresh each time you upload a training file — it
  isn't saved permanently between server restarts (restart `app.py` and
  you'll need to retrain). This keeps things simple for a student
  project; ask if you want it to persist to disk instead.
- This is Flask's development server — fine for your own machine and
  for demoing to your supervisor, not meant for public hosting.
- Rule thresholds live at the top of `rule_engine.py`; the ML/rule
  blending weights live at the top of `pipeline.py` — document your
  chosen values in your Methodology chapter.
