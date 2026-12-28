from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from train_temporal_model import TARGET, build_features, choose_threshold, summarize


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an ANN and evaluate on a held-out season.")
    parser.add_argument("--data", type=Path, default=Path("data/processed/tomato_valve_benchmark.csv"))
    parser.add_argument("--model-out", type=Path, default=Path("models/tomato_watering_ann_temporal.joblib"))
    parser.add_argument("--report-out", type=Path, default=Path("reports/tomato_watering_ann_temporal_evaluation.json"))
    args = parser.parse_args()

    df, features = build_features(pd.read_csv(args.data))
    train_season = df[df["season"].isin([2023, 2024, 2025])].copy()
    test = df[df["season"] == 2025].copy()
    if train_season.empty or test.empty:
        raise ValueError("Input must contain labeled season 2024 and 2025 rows.")

    # Adapt on early 2025, select the threshold on the next period, and keep
    # August 2025 as a later event-containing holdout. Later months have no positives.
    t_train = pd.Timestamp("2025-07-15", tz="UTC")
    t_test = pd.Timestamp("2025-08-01", tz="UTC")
    t_test_end = pd.Timestamp("2025-09-01", tz="UTC")
    fit_part = train_season[
        (train_season["season"].isin([2023, 2024]))
        | ((train_season["season"] == 2025) & (train_season["timestamp"] < t_train))
    ]
    validation = train_season[
        (train_season["season"] == 2025)
        & (train_season["timestamp"] >= t_train)
        & (train_season["timestamp"] < t_test)
    ]
    test = train_season[
        (train_season["season"] == 2025)
        & (train_season["timestamp"] >= t_test)
        & (train_season["timestamp"] < t_test_end)
    ]
    if fit_part[TARGET].nunique() < 2 or validation[TARGET].nunique() < 2:
        raise ValueError("The time-based 2024 fit/validation split must contain both label classes.")

    # Use a bounded balanced sample from the fit segment. Validation and 2025
    # retain their natural prevalence, and only the fit segment is resampled.
    fit_pos = fit_part[fit_part[TARGET].eq(1)]
    fit_neg = fit_part[fit_part[TARGET].eq(0)]
    class_sample_size = min(2000, len(fit_neg))
    neg_sample = fit_neg.sample(n=class_sample_size, random_state=42)
    pos_sample = fit_pos.sample(n=class_sample_size, replace=True, random_state=42)
    balanced_fit = pd.concat([neg_sample, pos_sample], ignore_index=True).sample(frac=1, random_state=42)
    X_fit = balanced_fit[features]
    y_fit = balanced_fit[TARGET].astype(int)
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("ann", MLPClassifier(
            hidden_layer_sizes=(32, 16),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            batch_size=1024,
            learning_rate_init=1e-3,
            max_iter=250,
            tol=1e-3,
            n_iter_no_change=8,
            random_state=42,
        )),
    ])
    with threadpool_limits(limits=1):
        model.fit(X_fit, y_fit)

    validation_prob = model.predict_proba(validation[features])[:, 1]
    threshold, validation_metrics = choose_threshold(
        validation[TARGET].to_numpy(dtype=int), validation_prob
    )
    test_prob = model.predict_proba(test[features])[:, 1]
    test_days = max((test["timestamp"].max() - test["timestamp"].min()).total_seconds() / 86400, 1.0)

    report = {
        "model": "ANN (MLPClassifier; hidden layers 32, 16)",
        "training_iterations": int(model.named_steps["ann"].n_iter_),
        "training_max_iterations": int(model.named_steps["ann"].max_iter),
        "training_converged": bool(model.named_steps["ann"].n_iter_ < model.named_steps["ann"].max_iter),
        "data": str(args.data),
        "feature_names": features,
        "training_seasons": [2023, 2024],
        "test_season": 2025,
        "split_note": "Fit includes 2023-2024 and 2025 before July 15; validation is July 15-31; unseen test is August 2025. September-November has no positive events in this dataset.",
        "model_fit_rows_before_oversampling": int(len(fit_part)),
        "model_fit_label_counts_before_oversampling": {
            str(k): int(v) for k, v in fit_part[TARGET].value_counts().sort_index().items()
        },
        "model_fit_rows_after_bounded_balancing": int(len(y_fit)),
        "balanced_training_rows_per_class": int(class_sample_size),
        "validation_rows": int(len(validation)),
        "validation_label_counts": {
            str(k): int(v) for k, v in validation[TARGET].value_counts().sort_index().items()
        },
        "validation_threshold_selection": "maximize F1 on 2024 validation data",
        "selected_threshold": float(threshold),
        "validation_metrics_at_selected_threshold": validation_metrics,
        "test_period": {
            "timestamp_start": test["timestamp"].min().isoformat(),
            "timestamp_end": test["timestamp"].max().isoformat(),
            "metrics": summarize(test[TARGET].to_numpy(dtype=int), test_prob, threshold, test_days),
        },
        "limitations": [
            "Training uses a bounded balanced sample from 2023 and early 2024; validation and test class ratios are real.",
            "Threshold selected on July 15-31, 2025; August 2025 is held out for final evaluation.",
            "A large validation-to-test change indicates year-to-year distribution shift.",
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
