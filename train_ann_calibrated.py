from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.neural_network import MLPClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from train_temporal_model import build_features, choose_threshold, summarize
from train_ann_improved import add_features

SENSOR_COLUMNS = ["electrical_conductivity","humidity","temperature"]
TARGET = "valve_opens_next_30min"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/processed/tomato_valve_benchmark.csv"))
    parser.add_argument("--model-out", type=Path, default=Path("models/tomato_watering_ann_calibrated.joblib"))
    parser.add_argument("--report-out", type=Path, default=Path("reports/tomato_watering_ann_calibrated_evaluation.json"))
    args = parser.parse_args()

    df, features = build_features(pd.read_csv(args.data))
    df = add_features(df)
    extra = []
    for col in SENSOR_COLUMNS:
        extra += [f"{col}_std3", f"{col}_delta1"]
    features = features + extra

    train_season = df[df["season"].isin([2023,2024])].copy()
    test = df[df["season"]==2025].copy()
    validation_source = train_season[train_season["season"]==2024]
    cutoff = validation_source["timestamp"].quantile(0.80)
    fit_part = train_season[(train_season["season"]==2023)|(train_season["timestamp"]<cutoff)]
    validation = validation_source[validation_source["timestamp"]>=cutoff]

    Xtr = fit_part[features]; ytr = fit_part[TARGET].astype(int).to_numpy()
    Xva = validation[features]; yva = validation[TARGET].astype(int).to_numpy()
    Xte = test[features]; yte = test[TARGET].astype(int).to_numpy()

    base = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(64,32), activation="relu", solver="adam",
                      learning_rate_init=0.001, max_iter=200, early_stopping=True,
                      validation_fraction=0.1, n_iter_no_change=10, random_state=42)
    )
    base.fit(Xtr, ytr)
    calibrated = CalibratedClassifierCV(base, method="isotonic", cv=3)
    calibrated.fit(Xtr, ytr)
    va_prob = calibrated.predict_proba(Xva)[:,1]
    thr, va_metrics = choose_threshold(yva, va_prob)
    va_pr = average_precision_score(yva, va_prob)
    test_prob = calibrated.predict_proba(Xte)[:,1]
    test_days = max((test["timestamp"].max()-test["timestamp"].min()).total_seconds()/86400,1.0)
    test_metrics = summarize(yte, test_prob, thr, test_days)
    report = {"validation_pr_auc": float(va_pr), "threshold": float(thr),
              "validation": va_metrics, "test_metrics": test_metrics, "features": features}
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": calibrated, "features": features, "threshold": float(thr)}, args.model_out)
    args.report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
