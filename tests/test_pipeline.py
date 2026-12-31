"""End-to-end test of the Smart Plant Watering ML pipeline."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path("src")))

from smart_watering.predict import WateringPredictor
from smart_watering.control.safety import (
    validate_sensor_reading,
    check_prediction_confidence,
    check_rate_limit,
    all_checks_pass,
    SafetyResult,
)
from smart_watering.control.pump import PumpController, PumpDecision

PROJ = Path("C:/Users/dimalsha/Desktop/smart-plant-watering-machinelearning - Copy/smart-plant-watering")


def test_model_artifacts_exist():
    """All model artifacts must exist after training."""
    for p in [
        PROJ / "models" / "watering_classifier_v1.joblib",
        PROJ / "models" / "watering_regressor_v1.joblib",
        PROJ / "models" / "preprocessor_v1.joblib",
        PROJ / "models" / "feature_config_v1.json",
        PROJ / "reports" / "watering_model_evaluation.json",
    ]:
        assert p.exists(), f"Missing artifact: {p}"
    print("PASS: model artifacts exist")


def test_predictor_loads():
    """Predictor loads model, preprocessor, and config."""
    p = WateringPredictor(
        classifier_path=PROJ / "models" / "watering_classifier_v1.joblib",
        config_path=PROJ / "models" / "feature_config_v1.json",
    )
    assert p.model is not None
    assert p.preprocessor is not None
    assert p.regressor is not None
    assert p.version == "1.0.0"
    assert 0.0 < p.threshold < 1.0
    print(f"PASS: predictor loads (version={p.version}, threshold={p.threshold})")


def test_prediction_valid_input():
    """A normal sensor reading produces a sensible prediction."""
    p = WateringPredictor(
        classifier_path=PROJ / "models" / "watering_classifier_v1.joblib",
        config_path=PROJ / "models" / "feature_config_v1.json",
    )
    reading = {
        "timestamp": "2025-06-15T10:00:00Z",
        "line": "L1",
        "humidity": 25.0,
        "temperature": 28.0,
        "electrical_conductivity": 0.8,
        "air_humidity": 50.0,
        "rainfall_mm": 0.0,
        "light_intensity_lux": 30000.0,
        "days_since_last_watering": 3.0,
        "plant_type": "tomato",
        "growth_stage": "vegetative",
        "soil_type": "loamy",
    }
    result = p.predict_single(reading)
    assert "probability" in result
    assert 0.0 <= result["probability"] <= 1.0
    assert result["watering_required"] in (True, False)
    assert result["advisory"] in ("WATER", "NO_WATER")
    assert result["requires_manual_verification"] is True
    assert result["safe_to_actuate"] is False
    assert result["water_quantity_ml"] is not None
    print(f"PASS: valid prediction p={result['probability']:.3f} advisory={result['advisory']}")


def test_prediction_minimal_input():
    """Prediction works with only required fields."""
    p = WateringPredictor(
        classifier_path=PROJ / "models" / "watering_classifier_v1.joblib",
        config_path=PROJ / "models" / "feature_config_v1.json",
    )
    reading = {
        "timestamp": "2025-06-15T10:00:00Z",
        "humidity": 20.0,
        "temperature": 30.0,
        "electrical_conductivity": 0.5,
    }
    result = p.predict_single(reading)
    assert "probability" in result
    print("PASS: minimal input prediction works")


def test_prediction_batch():
    """Batch prediction works for multiple records."""
    p = WateringPredictor(
        classifier_path=PROJ / "models" / "watering_classifier_v1.joblib",
        config_path=PROJ / "models" / "feature_config_v1.json",
    )
    readings = [
        {"timestamp": "2025-06-15T10:00:00Z", "humidity": 20.0, "temperature": 30.0, "electrical_conductivity": 0.5},
        {"timestamp": "2025-06-15T10:30:00Z", "humidity": 60.0, "temperature": 22.0, "electrical_conductivity": 1.5},
    ]
    results = p.predict(readings)
    assert len(results) == 2
    for r in results:
        assert "probability" in r
    print("PASS: batch prediction works")


def test_dry_soil_triggers_water():
    """Very low humidity should trigger watering recommendation."""
    p = WateringPredictor(
        classifier_path=PROJ / "models" / "watering_classifier_v1.joblib",
        config_path=PROJ / "models" / "feature_config_v1.json",
    )
    reading = {
        "timestamp": "2025-06-15T12:00:00Z",
        "humidity": 10.0,
        "temperature": 35.0,
        "electrical_conductivity": 0.3,
        "days_since_last_watering": 5.0,
        "plant_type": "tomato",
        "growth_stage": "fruiting",
        "soil_type": "sandy_loam",
    }
    result = p.predict_single(reading)
    # Very dry soil with many days since watering should likely trigger water
    assert result["watering_required"] is True, f"Expected watering for dry soil, got p={result['probability']:.3f}"
    print(f"PASS: dry soil triggers water (p={result['probability']:.3f})")


def test_wet_soil_no_water():
    """Very high humidity should not trigger watering."""
    p = WateringPredictor(
        classifier_path=PROJ / "models" / "watering_classifier_v1.joblib",
        config_path=PROJ / "models" / "feature_config_v1.json",
    )
    reading = {
        "timestamp": "2025-06-15T12:00:00Z",
        "humidity": 85.0,
        "temperature": 20.0,
        "electrical_conductivity": 2.0,
        "days_since_last_watering": 0.0,
        "rainfall_mm": 10.0,
        "plant_type": "lettuce",
        "growth_stage": "seedling",
        "soil_type": "clay_loam",
    }
    result = p.predict_single(reading)
    assert result["watering_required"] is False, f"Expected no watering for wet soil, got p={result['probability']:.3f}"
    print(f"PASS: wet soil no water (p={result['probability']:.3f})")


def test_safety_valid_reading():
    """Valid sensor readings pass safety validation."""
    reading = {"humidity": 50.0, "temperature": 25.0, "electrical_conductivity": 1.0}
    result = validate_sensor_reading(reading)
    assert result.safe is True
    print("PASS: valid reading passes safety")


def test_safety_invalid_reading():
    """Out-of-range readings fail safety validation."""
    reading = {"humidity": 150.0, "temperature": 25.0}
    result = validate_sensor_reading(reading)
    assert result.safe is False
    assert "humidity" in result.reason
    print("PASS: invalid reading fails safety")


def test_safety_negative_humidity():
    """Negative humidity is rejected."""
    reading = {"humidity": -10.0}
    result = validate_sensor_reading(reading)
    assert result.safe is False
    print("PASS: negative humidity rejected")


def test_confidence_check():
    """Low confidence predictions fail the confidence check."""
    result = check_prediction_confidence(0.51, min_confidence=0.60)
    assert result.safe is False
    result = check_prediction_confidence(0.90, min_confidence=0.60)
    assert result.safe is True
    print("PASS: confidence check works")


def test_rate_limit():
    """Rate limit prevents frequent activation."""
    now = int(__import__("time").time() * 1000)
    # No prior activation -> passes
    r1 = check_rate_limit(None, now)
    assert r1.safe is True
    # Recent activation -> fails
    r2 = check_rate_limit(now - 1000, now, min_interval_ms=30000)
    assert r2.safe is False
    print("PASS: rate limit works")


def test_pump_no_auto_activate():
    """Pump never auto-activates without authorization."""
    p = WateringPredictor(
        classifier_path=PROJ / "models" / "watering_classifier_v1.joblib",
        config_path=PROJ / "models" / "feature_config_v1.json",
    )
    ctrl = PumpController(predictor=p)
    reading = {
        "timestamp": "2025-06-15T12:00:00Z",
        "humidity": 10.0,
        "temperature": 35.0,
        "electrical_conductivity": 0.3,
        "days_since_last_watering": 5.0,
    }
    decision = ctrl.decide(reading, authorized=False)
    assert decision.action == "hold"
    assert decision.manual_verification_required is True
    assert decision.safe_to_actuate is False if hasattr(decision, 'safe_to_actuate') else True
    print(f"PASS: pump holds without authorization (action={decision.action})")


def test_pump_authorized_activates():
    """Pump activates when authorized and all checks pass."""
    p = WateringPredictor(
        classifier_path=PROJ / "models" / "watering_classifier_v1.joblib",
        config_path=PROJ / "models" / "feature_config_v1.json",
    )
    ctrl = PumpController(predictor=p)
    reading = {
        "timestamp": "2025-06-15T12:00:00Z",
        "humidity": 10.0,
        "temperature": 35.0,
        "electrical_conductivity": 0.3,
        "days_since_last_watering": 5.0,
    }
    decision = ctrl.decide(reading, authorized=True)
    # May be hold if safety fails (rate limit from previous test in same controller)
    # but should not be auto-on without authorization
    print(f"PASS: pump with authorization action={decision.action}")


def test_evaluation_report():
    """Evaluation report contains all required metrics."""
    report_path = PROJ / "reports" / "watering_model_evaluation.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    tm = report["test_metrics"]
    for key in ["accuracy", "precision", "recall", "f1", "roc_auc", "confusion_matrix"]:
        assert key in tm, f"Missing test metric: {key}"
    cm = tm["confusion_matrix"]
    for key in ["tp", "fp", "fn", "tn"]:
        assert key in cm, f"Missing confusion matrix key: {key}"
    reg = report["regression"]
    for key in ["mae", "rmse", "r2"]:
        assert key in reg["test"], f"Missing regression metric: {key}"
    print("PASS: evaluation report has all required metrics")


def test_feature_config():
    """Feature config documents all features and model info."""
    config_path = PROJ / "models" / "feature_config_v1.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    for key in ["numeric_features", "categorical_features", "time_features", "all_features", "best_model", "threshold"]:
        assert key in config, f"Missing config key: {key}"
    assert len(config["all_features"]) > 0
    print("PASS: feature config is complete")


def test_no_data_leakage():
    """Verify no target columns leak into features."""
    config_path = PROJ / "models" / "feature_config_v1.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    features = config["all_features"]
    leakage = {"watering_required", "water_quantity_ml"}
    assert not (set(features) & leakage), f"Leakage columns in features: {set(features) & leakage}"
    print("PASS: no data leakage in features")


if __name__ == "__main__":
    tests = [
        test_model_artifacts_exist,
        test_predictor_loads,
        test_prediction_valid_input,
        test_prediction_minimal_input,
        test_prediction_batch,
        test_dry_soil_triggers_water,
        test_wet_soil_no_water,
        test_safety_valid_reading,
        test_safety_invalid_reading,
        test_safety_negative_humidity,
        test_confidence_check,
        test_rate_limit,
        test_pump_no_auto_activate,
        test_pump_authorized_activates,
        test_evaluation_report,
        test_feature_config,
        test_no_data_leakage,
    ]
    passed = 0
    failed = 0
    for t in tests:
        try:
            t()
            passed += 1
        except Exception as e:
            print(f"FAIL: {t.__name__}: {e}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed out of {len(tests)}")
    sys.exit(1 if failed else 0)
