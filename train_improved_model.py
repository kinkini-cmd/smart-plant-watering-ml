from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import (ExtraTreesClassifier, RandomForestClassifier,
                              HistGradientBoostingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score)
from train_temporal_model import build_features, choose_threshold, summarize, grouped_alert_count

SENSOR_COLUMNS = ["electrical_conductivity", "humidity", "temperature"]
TARGET = "valve_opens_next_30min"

def add_features(df):
    df = df.copy()
    g = df.groupby(["season","line"], sort=False, observed=True)
    for col in SENSOR_COLUMNS:
        df[f"{col}_std3"] = g[col].transform(lambda s: s.rolling(3,min_periods=1).std())
        df[f"{col}_min3"] = g[col].transform(lambda s: s.rolling(3,min_periods=1).min())
        df[f"{col}_max3"] = g[col].transform(lambda s: s.rolling(3,min_periods=1).max())
        df[f"{col}_delta1"] = g[col].transform(lambda s: s.diff())
    return df

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/processed/tomato_valve_benchmark.csv"))
    parser.add_argument("--model-out", type=Path, default=Path("models/tomato_watering_improved.joblib"))
    parser.add_argument("--report-out", type=Path, default=Path("reports/tomato_watering_improved_evaluation.json"))
    args = parser.parse_args()

    df, features = build_features(pd.read_csv(args.data))
    df = add_features(df)
    extra = []
    for col in SENSOR_COLUMNS:
        extra += [f"{col}_std3", f"{col}_min3", f"{col}_max3", f"{col}_delta1"]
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

    models = {
      "logistic": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")),
      "random_forest": make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(n_estimators=200, min_samples_leaf=10, class_weight="balanced", n_jobs=-1, random_state=42)),
      "extra_trees": make_pipeline(SimpleImputer(strategy="median"), ExtraTreesClassifier(n_estimators=250, min_samples_leaf=10, class_weight="balanced", n_jobs=-1, random_state=42)),
      "hist_gb": make_pipeline(SimpleImputer(strategy="median"), HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, class_weight="balanced", random_state=42)),
    }

    results = {}
    best_name=None; best_score=-1; best_model=None; best_thr=None
    for name, m in models.items():
        m.fit(Xtr, ytr)
        va_prob = m.predict_proba(Xva)[:,1]
        thr, va_metrics = choose_threshold(yva, va_prob)
        va_pr = average_precision_score(yva, va_prob)
        results[name] = {"validation_pr_auc": float(va_pr), "threshold": float(thr), "validation": va_metrics}
        if va_pr > best_score:
            best_score = va_pr; best_name = name; best_model = m; best_thr = thr

    test_prob = best_model.predict_proba(Xte)[:,1]
    test_days = max((test["timestamp"].max()-test["timestamp"].min()).total_seconds()/86400,1.0)
    test_metrics = summarize(yte, test_prob, best_thr, test_days)
    report = {"best_model": best_name, "validation_comparison": results,
              "test_metrics": test_metrics, "features": features, "threshold": float(best_thr)}
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best_model, "features": features, "threshold": float(best_thr)}, args.model_out)
    args.report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
