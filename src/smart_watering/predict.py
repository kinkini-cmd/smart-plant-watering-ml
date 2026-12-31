"""Prediction pipeline for the Smart Plant Watering model.

Loads the trained classifier and regressor, transforms raw IoT sensor readings
into model features, and returns advisory predictions. This module never
actuates hardware — it is advisory only.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODEL_DIR = Path("models")
CLASSIFIER_PATH = MODEL_DIR / "watering_classifier_v1.joblib"
REGRESSOR_PATH = MODEL_DIR / "watering_regressor_v1.joblib"
PREPROCESSOR_PATH = MODEL_DIR / "preprocessor_v1.joblib"
CONFIG_PATH = MODEL_DIR / "feature_config_v1.json"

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


class WateringPredictor:
    """Loads trained model artifacts and produces watering advisories."""

    def __init__(
        self,
        classifier_path: Path = CLASSIFIER_PATH,
        regressor_path: Path = REGRESSOR_PATH,
        preprocessor_path: Path = PREPROCESSOR_PATH,
        config_path: Path = CONFIG_PATH,
    ) -> None:
        if not classifier_path.exists():
            raise FileNotFoundError(f"Classifier model not found: {classifier_path}")
        if not config_path.exists():
            raise FileNotFoundError(f"Feature config not found: {config_path}")

        self.bundle = joblib.load(classifier_path)
        self.model = self.bundle

        config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        self.config = config
        self.threshold = float(self.config.get("threshold", 0.5))
        self.feature_names = config.get("all_features", ALL_FEATURES)
        self.numeric_features = config.get("numeric_features", NUMERIC_FEATURES)
        self.categorical_features = config.get(
            "categorical_features", CATEGORICAL_FEATURES
        )
        self.time_features = config.get("time_features", TIME_FEATURES)
        self.target_classification = config.get(
            "target_classification", "watering_required"
        )
        self.target_regression = config.get(
            "target_regression", "water_quantity_ml"
        )

        self.preprocessor = None
        if preprocessor_path.exists():
            self.preprocessor = joblib.load(preprocessor_path)

        self.regressor = None
        if regressor_path.exists():
            self.regressor = joblib.load(regressor_path)

        self.version = config.get("version", "1.0.0")

    def _build_feature_frame(self, records: list[dict]) -> pd.DataFrame:
        """Convert raw IoT sensor records into a model-ready feature DataFrame."""
        rows = []
        for rec in records:
            ts = rec.get("timestamp")
            if ts is None:
                ts = datetime.now(timezone.utc)
            elif isinstance(ts, str):
                ts = pd.to_datetime(ts, utc=True)

            hour = ts.hour + ts.minute / 60.0
            day = ts.day_of_year
            row = {
                "humidity": float(rec.get("humidity", np.nan)),
                "temperature": float(rec.get("temperature", np.nan)),
                "electrical_conductivity": float(
                    rec.get("electrical_conductivity", np.nan)
                ),
                "air_humidity": float(rec.get("air_humidity", np.nan)),
                "rainfall_mm": float(rec.get("rainfall_mm", np.nan)),
                "light_intensity_lux": float(rec.get("light_intensity_lux", np.nan)),
                "days_since_last_watering": float(
                    rec.get("days_since_last_watering", np.nan)
                ),
                "line": str(rec.get("line", "L1")),
                "plant_type": str(rec.get("plant_type", "tomato")),
                "growth_stage": str(rec.get("growth_stage", "vegetative")),
                "soil_type": str(rec.get("soil_type", "loamy")),
                "hour_sin": float(np.sin(2 * np.pi * hour / 24.0)),
                "hour_cos": float(np.cos(2 * np.pi * hour / 24.0)),
                "doy_sin": float(np.sin(2 * np.pi * day / 365.25)),
                "doy_cos": float(np.cos(2 * np.pi * day / 365.25)),
            }
            rows.append(row)
        return pd.DataFrame(rows)

    def predict(self, records: list[dict] | dict) -> list[dict]:
        """Produce watering advisories for one or more sensor readings.

        Each input record should contain at minimum: humidity, temperature,
        electrical_conductivity, and timestamp. Optional: air_humidity,
        rainfall_mm, light_intensity_lux, days_since_last_watering, line,
        plant_type, growth_stage, soil_type.

        Returns a list of dicts with probability, predicted class, and
        advisory recommendation. Never actuates hardware.
        """
        if isinstance(records, dict):
            records = [records]

        X = self._build_feature_frame(records)
        X_model = X[self.feature_names]

        # The model Pipeline already contains a fitted preprocessor, so pass
        # raw features directly; no manual transformation needed.
        proba = self.model.predict_proba(X_model)[:, 1]
        pred = (proba >= self.threshold).astype(int)

        results = []
        for i, rec in enumerate(records):
            p = float(proba[i])
            recommended_water = bool(pred[i])
            result = {
                "probability": p,
                "threshold": self.threshold,
                "watering_required": recommended_water,
                "advisory": "WATER" if recommended_water else "NO_WATER",
                "confidence": p if recommended_water else 1.0 - p,
                "model_version": self.version,
                "model": self.config.get("best_model", "unknown"),
                "timestamp": rec.get("timestamp"),
            }

            # Regression: predicted water quantity (only meaningful when watering)
            if self.regressor is not None:
                qty = float(self.regressor.predict(X_model)[i])
                if not recommended_water:
                    qty = 0.0
                result["water_quantity_ml"] = round(qty, 2)
            else:
                result["water_quantity_ml"] = None

            # Safety flag: never auto-activate without verification
            result["requires_manual_verification"] = True
            result["safe_to_actuate"] = False

            results.append(result)

        return results

    def predict_single(self, record: dict) -> dict:
        """Convenience method for a single sensor reading."""
        return self.predict([record])[0]


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Run watering prediction on IoT sensor data (advisory only)."
    )
    parser.add_argument("--input", type=Path, required=True,
                        help="CSV with sensor columns (timestamp, humidity, temperature, electrical_conductivity, ...)")
    parser.add_argument("--model", type=Path, default=CLASSIFIER_PATH)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    records = df.to_dict("records")

    predictor = WateringPredictor(classifier_path=args.model, config_path=args.config)
    results = predictor.predict(records)

    for r in results:
        print(
            f"{r['timestamp']} | p={r['probability']:.3f} | "
            f"{r['advisory']} | qty={r['water_quantity_ml']}ml | "
            f"verify={r['requires_manual_verification']}"
        )


if __name__ == "__main__":
    main()
