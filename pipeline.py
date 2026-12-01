"""
pipeline.py

Shared ML logic used by the web dashboard (app.py). Same approach as
before: rule engine outputs become extra ML features ("rules-as-features"
hybrid), a Random Forest is trained, and rule score + ML probability are
combined into a final risk score.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

from rule_engine import score_transactions, RULE_POINTS

RULE_NAMES = list(RULE_POINTS.keys())
RULE_WEIGHT = 0.4
ML_WEIGHT = 0.6
ALERT_THRESHOLD = 0.5

REQUIRED_COLUMNS = [
    "trans_date_trans_time", "cc_num", "merchant", "category", "amt",
    "lat", "long", "merch_lat", "merch_long", "is_fraud",
]


def validate_columns(df: pd.DataFrame):
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    return missing


def build_features(scored_df: pd.DataFrame):
    df = scored_df.copy()
    df["hour"] = pd.to_datetime(df["trans_date_trans_time"]).dt.hour
    df["dist_home_km"] = np.sqrt(
        (df["lat"] - df["merch_lat"]) ** 2 + (df["long"] - df["merch_long"]) ** 2
    ) * 111

    for rule in RULE_NAMES:
        df[f"flag_{rule}"] = df["triggered_rules"].apply(lambda flags: int(rule in flags))

    category_dummies = pd.get_dummies(df["category"], prefix="cat")
    feature_cols = ["amt", "hour", "dist_home_km", "rule_score"] + [f"flag_{r}" for r in RULE_NAMES]
    X = pd.concat([df[feature_cols], category_dummies], axis=1)
    y = df["is_fraud"] if "is_fraud" in df.columns else None
    return X, y


def train(train_df: pd.DataFrame):
    """Trains on train_df, returns (model, feature_columns, metrics_dict)."""
    print(f"[pipeline] training requested on {len(train_df):,} rows", flush=True)

    print("[pipeline] running rule engine...", flush=True)
    scored = score_transactions(train_df)

    print("[pipeline] building ML features...", flush=True)
    X, y = build_features(scored)

    print("[pipeline] splitting train/test...", flush=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y if y.nunique() > 1 else None
    )

    print(f"[pipeline] fitting RandomForestClassifier on {len(X_train):,} rows "
          f"(this is usually the slow step on large datasets)...", flush=True)
    model = RandomForestClassifier(
        n_estimators=300, max_depth=10, class_weight="balanced",
        random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)
    print("[pipeline] model fit complete, evaluating...", flush=True)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "report": classification_report(y_test, y_pred, digits=3, output_dict=True),
        "report_text": classification_report(y_test, y_pred, digits=3),
        "roc_auc": float(roc_auc_score(y_test, y_proba)) if y_test.nunique() > 1 else None,
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "n_rows": int(len(train_df)),
        "n_fraud": int(train_df["is_fraud"].sum()),
    }
    print(f"[pipeline] training done. ROC-AUC={metrics['roc_auc']}", flush=True)
    return model, list(X.columns), metrics


def detect(test_df: pd.DataFrame, model, feature_columns):
    """Scores test_df with rule engine + trained model, returns scored dataframe."""
    print(f"[pipeline] detection requested on {len(test_df):,} rows", flush=True)

    scored = score_transactions(test_df)

    print("[pipeline] running ML model on scored transactions...", flush=True)
    X, _ = build_features(scored)
    X = X.reindex(columns=feature_columns, fill_value=0)

    ml_proba = model.predict_proba(X)[:, 1]
    max_rule = scored["rule_score"].max()
    rule_score_norm = scored["rule_score"] / max_rule if max_rule > 0 else scored["rule_score"]

    scored["ml_probability"] = ml_proba
    scored["final_risk_score"] = (RULE_WEIGHT * rule_score_norm) + (ML_WEIGHT * ml_proba)
    scored["alert"] = scored["final_risk_score"] >= ALERT_THRESHOLD

    print(f"[pipeline] detection done. {int(scored['alert'].sum())} alerts out of {len(scored):,}", flush=True)
    return scored
