"""
 Train, Evaluate, and Save the Failure Classifier

Loads cleaned_data.csv, trains a Random Forest with cross-validation,
handles class imbalance, and saves the model to outputs/model.joblib

"""

import pandas as pd
import numpy as np
import joblib
import json
import os

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)


# CONFIG

DATA_PATH    = "data/cleaned_data.csv"
MODEL_PATH   = "outputs/model.joblib"
METRICS_PATH = "outputs/metrics.json"
RANDOM_SEED  = 42

FEATURES = [
    "air_temp_k",
    "proc_temp_k",
    "rot_speed_rpm",
    "torque_nm",
    "tool_wear_min",
    "type_encoded",
    "temp_diff",
    "power_estimate",
    "efficiency_ratio",
    "wear_rate",
    "heat_dissipation",
]

TARGET = "machine_failure"



# LOAD DATA
def load_data():
    print("\n[DATA] Loading cleaned data...")
    df = pd.read_csv(DATA_PATH)

    # Keep only columns that exist 
    available = [f for f in FEATURES if f in df.columns]
    missing   = [f for f in FEATURES if f not in df.columns]
    if missing:
        print(f"  Features not found : {missing}")

    X = df[available].fillna(df[available].median())
    y = df[TARGET]

    print(f"  Features used : {len(available)}")
    print(f"  Rows          : {len(X):,}")
    print(f"  Failure rate  : {y.mean():.2%}  (class imbalance — handled with class_weight)")
    return X, y, available



# BUILD PIPELINE
def build_pipeline() -> Pipeline:
    """
    StandardScaler + RandomForest.
    class_weight='balanced' compensates for the ~3.4% failure minority class.
    n_estimators=100 is enough for 10k rows and keeps RAM usage low.
    """
    clf = RandomForestClassifier(
        n_estimators=100,         
        max_depth=10,             # prevents overfitting
        min_samples_leaf=5,
        class_weight="balanced",  # to cater for imbalanced failure data
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", clf),
    ])



# CROSS-VALIDATION
def cross_validate(pipeline, X, y):
    print("\n Running 5-fold stratified cross-validation...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    roc_scores = cross_val_score(pipeline, X, y, cv=cv, scoring="roc_auc")
    pr_scores  = cross_val_score(pipeline, X, y, cv=cv, scoring="average_precision")

    print(f"  ROC-AUC  : {roc_scores.mean():.4f} ± {roc_scores.std():.4f}")
    print(f"  Avg Prec : {pr_scores.mean():.4f} ± {pr_scores.std():.4f}")
    return roc_scores.mean(), pr_scores.mean()



# EVALUATE ON HOLDOUT
def evaluate(pipeline, X_test, y_test, feature_names):
    print("\n Holdout test set results...")
    y_pred  = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    roc_auc = roc_auc_score(y_test, y_proba)
    avg_pr  = average_precision_score(y_test, y_proba)
    cm      = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    print(f"\n  ROC-AUC           : {roc_auc:.4f}")
    print(f"  Average Precision : {avg_pr:.4f}")
    print(f"\n  Confusion Matrix:")
    print(f"    True Positives   : {tp}")
    print(f"    False Positives  : {fp}")
    print(f"    False Negatives  : {fn}")
    print(f"    True Negatives   : {tn}")
    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["No Failure", "Failure"]))

    # Feature importance
    rf = pipeline.named_steps["clf"]
    importances = pd.Series(rf.feature_importances_, index=feature_names)
    print("  Feature Importances (top 10):")
    for feat, score in importances.nlargest(10).items():
        bar = "█" * int(score * 150)
        print(f"    {feat:<25} {score:.4f}  {bar}")

    return {
        "roc_auc"            : round(roc_auc, 4),
        "average_precision"  : round(avg_pr, 4),
        "confusion_matrix"   : cm.tolist(),
        "true_positives"     : int(tp),
        "false_positives"    : int(fp),
        "false_negatives"    : int(fn),
        "true_negatives"     : int(tn),
        "feature_importances": importances.round(4).to_dict(),
    }

#SAVE
def save_artifacts(pipeline, feature_names, metrics):
    os.makedirs("outputs", exist_ok=True)

    # Save model + feature list together so predictor knows what columns to use
    joblib.dump({"pipeline": pipeline, "features": feature_names}, MODEL_PATH)
    print(f"\n saved to {MODEL_PATH}")

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f" Metrics saved → {METRICS_PATH}")



# MAIN
if __name__ == "__main__":
    X, y, feature_names = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_SEED
    )
    print(f"  Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    pipeline = build_pipeline()

    cv_roc, cv_pr = cross_validate(pipeline, X_train, y_train)

    pipeline.fit(X_train, y_train)

    metrics = evaluate(pipeline, X_test, y_test, feature_names)
    metrics["cv_roc_auc"] = round(cv_roc, 4)
    metrics["cv_avg_pr"]  = round(cv_pr, 4)

    save_artifacts(pipeline, feature_names, metrics)
    print("\n complete")
