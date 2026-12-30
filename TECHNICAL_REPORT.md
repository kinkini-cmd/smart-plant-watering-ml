# Smart Plant Watering Machine Learning System — Technical Investigation Report

## 1. Executive Summary
The project is a research-style machine learning pipeline for predicting valve-opening events in tomato cultivation using multi-year IoT sensor data. It does **not** implement real-time automatic pump control: `moisture_rule.py` and `ann_advisory.py` are explicitly advisory only, and `src/smart_watering/control/` is empty. ML is integrated offline (training/evaluation), not in an irrigation actuator loop.

## 2. Introduction
Located at `smart-plant-watering/`. Contains data pipelines, notebooks, trained models, reports, and tests. Language: Python. Libraries: pandas, numpy, scikit-learn, joblib, imbalanced-learn.

## 3. Problem Statement
Predict whether a water valve will open in the next 30 minutes from soil/environmental sensor readings, and provide advisory moisture hysteresis guidance. Real closed-loop irrigation is not implemented.

## 4. Project Objectives
- Build valve-event prediction model from tomato IoT data.
- Provide advisory moisture threshold recommendation.
- Provide ANN advisory for latest sensor row.
- Evaluate generalization to unseen 2025 data.

## 5. Existing System Analysis
Project tree (key): `src/smart_watering/` (data, features, train), `models/`, `reports/`, `notebooks/`, `tests/`, `hardware/` (empty md files), top-level scripts `train_temporal_model.py`, `train_ann_model.py`, `moisture_rule.py`, `ann_advisory.py`, `benchmark_model_eval.py`.

## 6. Technologies and Tools
Python, pandas, numpy, scikit-learn (ExtraTrees), joblib, imbalanced-learn. No hardware SDK, no scheduler, no GPIO.

## 7. Dataset Description
Source: "IoT Dataset from an Evolving Tomato Cultivation" (2023–2025). Processed benchmark `data/processed/tomato_valve_benchmark.csv`. Target `valve_opens_next_30min`. ~230,047 rows (2023+2024). Features: electrical_conductivity, humidity, temperature, line, rolling mean3, delta2, missingness, hour/day-of-year sin/cos.

## 8. Data Preprocessing
`data/clean.py`: missing indicator for EC, median imputation. `data/load.py`: leakage guard. Features use causal rolling within season/line.

## 9. Machine Learning Methodology
ExtraTreesClassifier (report model name "SimpleImputer + ExtraTreesClassifier") with temporal split: train 2023+early 2024, validate later 2024, test 2025. Threshold selected by F1 on validation. Also logistic regression experiments in `src/smart_watering/train.py` and ANN (`train_ann_model.py`).

## 10. System Architecture
Offline ML pipeline: raw CSV → merge/clean → feature engineering → train → evaluate → report. No runtime coupling to hardware.

## 11. Hardware and Software Implementation
`hardware/setup.md` and `wiring.md` are empty. No pump control code. Pump module `src/smart_watering/control/pump.py` empty. Safety module empty. Moisture rule is advisory only.

## 12. Automatic Irrigation Process
Not implemented in hardware. `moisture_rule.py` implements hysteresis recommendation (start below dry, stop above wet) at 30-min resampling, prints advisory. No actuation.

## 13. Testing and Results
Tests: `test_data_cleaning.py` (4 tests), `test_features.py` empty, `test_safety.py` empty. Model eval (temporal): validation threshold 0.526, precision 0.265, recall 0.233, F1 0.248; 2025 test precision 0.072, recall 0.029, F1 0.041, 17 TP / 218 FP / 575 FN. ANN: 1 of 316 valve events detected, 1300 false alerts (per README). ROC-AUC 0.875.

## 14. Discussion
High ROC-AUC but poor precision/recall on rare events. Class imbalance severe (~0.3%). Model not suitable for autonomous control.

## 15. Limitations
Empty hardware/control modules, empty tests, advisory-only scripts, no real sensor integration, no 30-min scheduler, threshold tuning on validation only but poor test performance, possible bugs in tests (e.g., `test_split_integrity` trivially passes).

## 16. Future Improvements
Implement real pump control with safety interlocks, collect labeled on-site data, handle imbalance (cost-sensitive, better features), add integration tests, calibrate moisture thresholds, add monitoring/scheduling, validate on actual tomato plant.

## 17. Conclusion
The project is primarily an offline ML experimentation framework with advisory utilities; the described automatic watering loop is not implemented in code.
