from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

SENSOR_COLUMNS = ["electrical_conductivity", "humidity", "temperature"]
TARGET = "valve_opens_next_30min"


def build_features(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Build causal features from current and earlier sensor readings only."""
    df = raw.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp", TARGET, "season", "line"])
    df["season"] = pd.to_numeric(df["season"], errors="coerce")
    df["line"] = pd.to_numeric(df["line"], errors="coerce")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=["season", "line", TARGET])
    df = df[df[TARGET].isin([0, 1])].copy()

    for col in SENSOR_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # These values represent sensor encoding errors in the source files.
    df.loc[df["electrical_conductivity"].isin([0, 65535, 655.35]), "electrical_conductivity"] = np.nan
    for col in ("humidity", "temperature"):
        df.loc[df[col].isin([65535, 655.35]), col] = np.nan
        df.loc[df[col] < 0, col] = np.nan

    df = df.sort_values(["season", "line", "timestamp"], kind="stable").reset_index(drop=True)
    for col in SENSOR_COLUMNS:
        df[f"{col}_missing"] = df[col].isna().astype("int8")

    grouped = df.groupby(["season", "line"], sort=False, observed=True)
    features = list(SENSOR_COLUMNS) + ["line"]
    for col in SENSOR_COLUMNS:
        # Current reading is available at prediction time; rolling windows never use future rows.
        mean_col = f"{col}_mean3"
        delta_col = f"{col}_delta2"
        df[mean_col] = grouped[col].transform(lambda s: s.rolling(3, min_periods=1).mean())
        df[delta_col] = grouped[col].transform(lambda s: s - s.shift(2))
        features.extend([mean_col, delta_col, f"{col}_missing"])

    hour = df["timestamp"].dt.hour + df["timestamp"].dt.minute / 60
    day = df["timestamp"].dt.day_of_year
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["doy_sin"] = np.sin(2 * np.pi * day / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * day / 365.25)
    features.extend(["hour_sin", "hour_cos", "doy_sin", "doy_cos"])
    return df, features


def choose_threshold(y: np.ndarray, probability: np.ndarray) -> tuple[float, dict]:
    precision, recall, thresholds = precision_recall_curve(y, probability)
    if len(thresholds) == 0:
        raise ValueError("Validation scores do not contain a usable threshold.")
    # F1 balances catching events (recall) with avoiding false alerts (precision).
    f1_values = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    best = int(np.argmax(f1_values))
    threshold = float(thresholds[best])
    pred = (probability >= threshold).astype(int)
    return threshold, {
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "accuracy": float(np.mean(pred == y)),
        "false_alerts": int(((pred == 1) & (y == 0)).sum()),
    }


def summarize(y: np.ndarray, probability: np.ndarray, threshold: float, days: float | None = None) -> dict:
    pred = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    result = {
        "rows": int(len(y)),
        "positive_rows": int(y.sum()),
        "negative_rows": int((y == 0).sum()),
        "positive_rate": float(y.mean()),
        "threshold": float(threshold),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y, probability)),
        "roc_auc": float(roc_auc_score(y, probability)) if len(np.unique(y)) == 2 else None,
        "confusion_matrix": {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)},
    }
    if days is not None:
        result["false_alerts_per_day"] = float(fp / days)
        result["total_alerts_per_day"] = float((tp + fp) / days)
    return result


def grouped_alert_count(frame: pd.DataFrame, predicted: np.ndarray, gap_minutes: int = 30) -> int:
    """Count nearby positive predictions on the same line as one user-facing alert."""
    alerts = frame.loc[predicted, ["line", "timestamp"]].sort_values(["line", "timestamp"])
    if alerts.empty:
        return 0
    gap = pd.Timedelta(minutes=gap_minutes)
    previous = alerts.groupby("line")["timestamp"].shift()
    return int((previous.isna() | ((alerts["timestamp"] - previous) > gap)).sum())


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a temporal valve-opening model and test on a held-out season.")
    parser.add_argument("--data", type=Path, default=Path("data/processed/tomato_valve_benchmark.csv"))
    parser.add_argument("--model-out", type=Path, default=Path("models/tomato_watering_temporal_extratrees.joblib"))
    parser.add_argument("--report-out", type=Path, default=Path("reports/tomato_watering_temporal_evaluation.json"))
    args = parser.parse_args()

    df, features = build_features(pd.read_csv(args.data))
    train_season = df[df["season"].isin([2023, 2024])].copy()
    test = df[df["season"] == 2025].copy()
    if train_season.empty or test.empty:
        raise ValueError("Input must contain labeled season 2024 and 2025 rows.")

    # Make the validation cutoff chronological and keep 2025 completely untouched until final evaluation.
    validation_source = train_season[train_season["season"] == 2024]
    cutoff = validation_source["timestamp"].quantile(0.80)
    fit_part = train_season[(train_season["season"] == 2023) | (train_season["timestamp"] < cutoff)]
    validation = validation_source[validation_source["timestamp"] >= cutoff]
    if fit_part[TARGET].nunique() < 2 or validation[TARGET].nunique() < 2:
        raise ValueError("The time-based 2024 fit/validation split must contain both label classes.")

    model_kwargs = dict(
        n_estimators=250,
        min_samples_leaf=10,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    )
    def make_model():
        return make_pipeline(
            SimpleImputer(strategy="median"),
            ExtraTreesClassifier(**model_kwargs),
        )

    validation_model = make_model()
    validation_model.fit(fit_part[features], fit_part[TARGET].astype(int))
    validation_prob = validation_model.predict_proba(validation[features])[:, 1]
    threshold, validation_at_threshold = choose_threshold(
        validation[TARGET].to_numpy(dtype=int), validation_prob
    )
    threshold_comparison = []
    for candidate in (0.063, 0.08, 0.10, threshold):
        pred = validation_prob >= candidate
        item = summarize(validation[TARGET].to_numpy(dtype=int), validation_prob, candidate)
        item["grouped_alerts_30min"] = grouped_alert_count(validation, pred)
        threshold_comparison.append(item)

    # Keep the calibrated model so the validation-selected threshold matches its score scale.
    # Evaluate once on the untouched 2025 season.
    model = validation_model
    test_prob = model.predict_proba(test[features])[:, 1]
    test_days = max((test["timestamp"].max() - test["timestamp"].min()).total_seconds() / 86400, 1.0)
    test_pred = test_prob >= threshold
    test_detail = test[["timestamp", "line", TARGET]].copy()
    test_detail["probability"] = test_prob
    test_detail["predicted"] = test_pred.astype(int)
    test_detail["month"] = test_detail["timestamp"].dt.strftime("%Y-%m")
    monthly = {}
    for key, part in test_detail.groupby("month"):
        monthly[key] = summarize(part[TARGET].to_numpy(dtype=int), part["probability"].to_numpy(), threshold)
    by_line = {}
    for key, part in test_detail.groupby("line"):
        by_line[str(key)] = summarize(part[TARGET].to_numpy(dtype=int), part["probability"].to_numpy(), threshold)
    report = {
        "model": "SimpleImputer + ExtraTreesClassifier",
        "data": str(args.data),
        "feature_names": features,
        "feature_note": "Sensor rolling means and two-reading changes use only current and past rows within season and line.",
        "train_season": 2024,
        "available_2023_2024_rows": int(len(train_season)),
        "model_fit_rows": int(len(fit_part)),
        "model_fit_label_counts": {str(k): int(v) for k, v in fit_part[TARGET].value_counts().sort_index().items()},
        "validation_period": {
            "timestamp_start": validation["timestamp"].min().isoformat(),
            "timestamp_end": validation["timestamp"].max().isoformat(),
            "rows": int(len(validation)),
            "label_counts": {str(k): int(v) for k, v in validation[TARGET].value_counts().sort_index().items()},
            "threshold_selection_method": "maximize F1 on 2024 validation data (balances precision and recall)",
            "threshold_comparison": threshold_comparison,
            "selected_threshold": float(threshold),
            "metrics_at_selected_threshold": validation_at_threshold,
        },
        "test_season": 2025,
        "test_period": {
            "timestamp_start": test["timestamp"].min().isoformat(),
            "timestamp_end": test["timestamp"].max().isoformat(),
            "metrics": summarize(test[TARGET].to_numpy(dtype=int), test_prob, threshold, test_days),
            "monthly_metrics": monthly,
            "line_metrics": by_line,
            "grouped_alerts_30min": grouped_alert_count(test, test_pred),
        },
        "limitations": [
            "The model is fit on 2023 plus early 2024; later 2024 selects the threshold, and 2025 remains untouched for evaluation.",
            "Sensor trends are based on row order within each line and season.",
            "The test class is rare, so precision and false alerts per day should be reviewed alongside recall.",
        ],
    }

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": features, "threshold": threshold}, args.model_out)
    args.report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved model: {args.model_out}")
    print(f"Saved report: {args.report_out}")


if __name__ == "__main__":
    main()
