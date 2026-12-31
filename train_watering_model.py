"""Training pipeline for the Smart Plant Watering model using the new dataset.

Trains classification (watering_required) and regression (water_quantity_ml)
models, compares multiple algorithms, evaluates with standard metrics, and saves
the best model together with preprocessing objects and feature configuration.

Usage:
    python train_watering_model.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    RandomForestClassifier,
)
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.inspection import permutation_importance

DATA_PATH = Path("data/raw/smart_plant_watering_synthetic_10000.csv")
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")
PROCESSED_DIR = Path("data/processed")

CLASSIFICATION_TARGET = "watering_required"
REGRESSION_TARGET = "water_quantity_ml"

NUMERIC_FEATURES = [
    "humidity",
    "temperature",
    "electrical_conductivity",
    "air_humidity",
    "rainfall_mm",
    "light_intensity_lux",
    "days_since_last_watering",
]

CATEGORICAL_FEATURES = ["line", "plant_type", "growth_stage", "soil_type"]

TIME_FEATURES = ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + TIME_FEATURES

RANDOM_STATE = 42


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp"])
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    hour = df["timestamp"].dt.hour + df["timestamp"].dt.minute / 60.0
    day = df["timestamp"].dt.day_of_year
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    df["doy_sin"] = np.sin(2 * np.pi * day / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * day / 365.25)
    return df


def build_preprocessor() -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
            ("pass", "passthrough", TIME_FEATURES),
        ]
    )
    return preprocessor


def split_data(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    df = df.sort_values("timestamp").reset_index(drop=True)
    X = df[ALL_FEATURES].copy()
    y_clf = df[CLASSIFICATION_TARGET].astype(int).to_numpy()
    y_reg = df[REGRESSION_TARGET].astype(float).to_numpy()

    X_trainval, X_test, y_trainval_clf, y_test_clf, y_trainval_reg, y_test_reg = (
        train_test_split(
            X,
            y_clf,
            y_reg,
            test_size=0.20,
            random_state=RANDOM_STATE,
            stratify=y_clf,
            shuffle=True,
        )
    )
    X_train, X_val, y_train_clf, y_val_clf, y_train_reg, y_val_reg = train_test_split(
        X_trainval,
        y_trainval_clf,
        y_trainval_reg,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y_trainval_clf,
        shuffle=True,
    )
    return (
        X_train,
        X_val,
        X_test,
        y_train_clf,
        y_val_clf,
        y_test_clf,
        y_train_reg,
        y_val_reg,
        y_test_reg,
    )


def get_classification_models() -> dict[str, Pipeline]:
    preprocessor = build_preprocessor()
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        min_samples_leaf=10,
                        class_weight="balanced",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "extra_trees": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    ExtraTreesClassifier(
                        n_estimators=300,
                        min_samples_leaf=10,
                        class_weight="balanced",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    HistGradientBoostingClassifier(
                        max_iter=300,
                        learning_rate=0.05,
                        max_depth=6,
                        min_samples_leaf=20,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def evaluate_classification(
    name: str,
    model: Pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    metrics = {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, proba)) if len(np.unique(y)) == 2 else None,
        "confusion_matrix": {
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
        },
        "counts": {"pos": int(y.sum()), "neg": int((y == 0).sum())},
    }
    return metrics


def find_best_threshold(model: Pipeline, X: pd.DataFrame, y: np.ndarray) -> float:
    proba = model.predict_proba(X)[:, 1]
    best_thr = 0.5
    best_f1 = -1.0
    for i in range(1, 100):
        thr = i / 100.0
        pred = (proba >= thr).astype(int)
        f1 = f1_score(y, pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr
    return float(best_thr)


def evaluate_regression(model: Pipeline, X: pd.DataFrame, y: np.ndarray) -> dict:
    pred = model.predict(X)
    mae = mean_absolute_error(y, pred)
    mse = mean_squared_error(y, pred)
    rmse = float(mse ** 0.5)
    r2 = r2_score(y, pred)
    return {
        "mae": float(mae),
        "mse": float(mse),
        "rmse": rmse,
        "r2": float(r2),
        "predictions_sample": pred[:5].tolist(),
        "actual_sample": y[:5].tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Smart Plant Watering models on the new dataset."
    )
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--model-out", type=Path, default=MODEL_DIR / "watering_classifier_v1.joblib")
    parser.add_argument("--regressor-out", type=Path, default=MODEL_DIR / "watering_regressor_v1.joblib")
    parser.add_argument("--preprocessor-out", type=Path, default=MODEL_DIR / "preprocessor_v1.joblib")
    parser.add_argument("--config-out", type=Path, default=MODEL_DIR / "feature_config_v1.json")
    parser.add_argument("--report-out", type=Path, default=REPORT_DIR / "watering_model_evaluation.json")
    parser.add_argument("--processed-out", type=Path, default=PROCESSED_DIR / "watering_training_dataset.csv")
    args = parser.parse_args()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load and prepare ──────────────────────────────────────────────
    df = load_data(args.data)
    df = add_time_features(df)
    df.to_csv(args.processed_out, index=False)

    (
        X_train,
        X_val,
        X_test,
        y_train_clf,
        y_val_clf,
        y_test_clf,
        y_train_reg,
        y_val_reg,
        y_test_reg,
    ) = split_data(df)

    print(f"Train rows: {len(X_train)}, Val rows: {len(X_val)}, Test rows: {len(X_test)}")
    print(f"Train positive rate: {y_train_clf.mean():.4f}")
    print(f"Val positive rate:   {y_val_clf.mean():.4f}")
    print(f"Test positive rate:  {y_test_clf.mean():.4f}")

    # ── Train and compare classification models ───────────────────────
    models = get_classification_models()
    results = {}
    best_name = None
    best_score = -1.0
    best_model = None
    best_thr = 0.5

    for name, model in models.items():
        model.fit(X_train, y_train_clf)
        val_metrics = evaluate_classification(name, model, X_val, y_val_clf)
        val_auc = val_metrics["roc_auc"] if val_metrics["roc_auc"] is not None else 0.0
        results[name] = {"validation": val_metrics}
        print(f"\n{name}: val_f1={val_metrics['f1']:.4f} val_auc={val_auc:.4f} "
              f"val_precision={val_metrics['precision']:.4f} val_recall={val_metrics['recall']:.4f}")
        if val_auc > best_score:
            best_score = val_auc
            best_name = name
            best_model = model

    # Threshold tuning on validation
    best_thr = find_best_threshold(best_model, X_val, y_val_clf)
    print(f"\nBest model: {best_name} | best threshold: {best_thr:.4f}")

    # ── Final test evaluation ─────────────────────────────────────────
    test_metrics = evaluate_classification(best_name, best_model, X_test, y_test_clf, threshold=best_thr)
    print(f"\nTest results (thr={best_thr:.4f}):")
    print(f"  accuracy={test_metrics['accuracy']:.4f} precision={test_metrics['precision']:.4f} "
          f"recall={test_metrics['recall']:.4f} f1={test_metrics['f1']:.4f} roc_auc={test_metrics['roc_auc']:.4f}")
    print(f"  confusion: {test_metrics['confusion_matrix']}")

    # Overfitting check: train vs val vs test
    train_metrics = evaluate_classification(best_name, best_model, X_train, y_train_clf, threshold=best_thr)
    val_metrics_final = evaluate_classification(best_name, best_model, X_val, y_val_clf, threshold=best_thr)
    print(f"\nOverfitting check (f1): train={train_metrics['f1']:.4f} val={val_metrics_final['f1']:.4f} test={test_metrics['f1']:.4f}")

    # ── Regression model ──────────────────────────────────────────────
    from sklearn.ensemble import HistGradientBoostingRegressor

    reg_preprocessor = build_preprocessor()
    reg_model = Pipeline(
        steps=[
            ("preprocessor", reg_preprocessor),
            (
                "regressor",
                HistGradientBoostingRegressor(
                    max_iter=300,
                    learning_rate=0.05,
                    max_depth=6,
                    min_samples_leaf=20,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    reg_model.fit(X_train, y_train_reg)
    reg_test_metrics = evaluate_regression(reg_model, X_test, y_test_reg)
    reg_val_metrics = evaluate_regression(reg_model, X_val, y_val_reg)
    print(f"\nRegression test: mae={reg_test_metrics['mae']:.2f} rmse={reg_test_metrics['rmse']:.2f} r2={reg_test_metrics['r2']:.4f}")
    print(f"Regression val:   mae={reg_val_metrics['mae']:.2f} rmse={reg_val_metrics['rmse']:.2f} r2={reg_val_metrics['r2']:.4f}")

    # ── Feature importance (permutation importance on validation) ─────
    clf_preprocessor = best_model.named_steps["preprocessor"]
    feature_names = get_feature_names(clf_preprocessor)
    perm_result = permutation_importance(
        best_model, X_val, y_val_clf,
        n_repeats=5, random_state=RANDOM_STATE, scoring="f1",
    )
    importance = list(zip(feature_names, perm_result.importances_mean))
    importance.sort(key=lambda x: x[1], reverse=True)
    print("\nTop 10 features (permutation importance):")
    for feat, imp in importance[:10]:
        print(f"  {feat}: {imp:.4f}")

    # ── Save artifacts ────────────────────────────────────────────────
    clf_preprocessor = best_model.named_steps["preprocessor"]
    joblib.dump(best_model, args.model_out)
    joblib.dump(reg_model, args.regressor_out)
    joblib.dump(clf_preprocessor, args.preprocessor_out)

    config = {
        "version": "1.0.0",
        "target_classification": CLASSIFICATION_TARGET,
        "target_regression": REGRESSION_TARGET,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "time_features": TIME_FEATURES,
        "all_features": ALL_FEATURES,
        "best_model": best_name,
        "threshold": best_thr,
        "random_state": RANDOM_STATE,
        "dataset": str(args.data),
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "val_rows": int(len(X_val)),
        "test_rows": int(len(X_test)),
        "iot_compatible_features": NUMERIC_FEATURES + TIME_FEATURES,
    }
    args.config_out.write_text(json.dumps(config, indent=2), encoding="utf-8")

    report = {
        "version": "1.0.0",
        "model": best_name,
        "threshold": best_thr,
        "data": str(args.data),
        "features": ALL_FEATURES,
        "train_metrics": train_metrics,
        "validation_metrics": val_metrics_final,
        "test_metrics": test_metrics,
        "regression": {
            "model": "HistGradientBoostingRegressor",
            "validation": reg_val_metrics,
            "test": reg_test_metrics,
        },
        "feature_importance": importance[:20],
        "overfitting_check": {
            "train_f1": train_metrics["f1"],
            "val_f1": val_metrics_final["f1"],
            "test_f1": test_metrics["f1"],
        },
    }
    args.report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved model: {args.model_out}")
    print(f"Saved regressor: {args.regressor_out}")
    print(f"Saved preprocessor: {args.preprocessor_out}")
    print(f"Saved config: {args.config_out}")
    print(f"Saved report: {args.report_out}")
    print(f"Saved processed data: {args.processed_out}")


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    names = []
    for name, trans, cols in preprocessor.transformers_:
        if name == "num":
            names.extend(list(cols))
        elif name == "cat":
            ohe = trans.named_steps["onehot"]
            try:
                cat_names = ohe.get_feature_names_out(list(cols))
                names.extend(cat_names.tolist())
            except Exception:
                names.extend([f"{c}_encoded" for c in cols])
        elif name == "pass":
            names.extend(list(cols))
        else:
            names.extend(list(cols))
    return names


def get_feature_importance(clf, feature_names: list[str]) -> list[tuple[str, float]]:
    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
    elif hasattr(clf, "coef_"):
        importances = np.abs(clf.coef_[0])
    else:
        return []
    if len(feature_names) != len(importances):
        return [(f"feature_{i}", float(imp)) for i, imp in enumerate(importances)]
    pairs = list(zip(feature_names, importances))
    pairs.sort(key=lambda x: x[1], reverse=True)
    return pairs


if __name__ == "__main__":
    main()
