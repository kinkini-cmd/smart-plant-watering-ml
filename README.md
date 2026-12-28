# Smart plant watering

## Train and evaluate the valve-opening model

Run from the project root (the existing `benchmark_model_eval.py` command also invokes this workflow):

```powershell
.\.venv\Scripts\python.exe train_temporal_model.py
```

The workflow reads `data/processed/tomato_valve_benchmark.csv`, maps known sensor error values to missing, and creates current sensor, rolling three-reading mean, two-reading change, missingness, time-of-day, day-of-year, and line features. Rolling features only use current and earlier readings within each season and line.

It uses 2023 plus the earlier 80% of 2024 for training, the later 20% of 2024 for threshold selection, and 2025 as an untouched final evaluation. The threshold maximizes F1 on the 2024 validation period.

Outputs:

- `models/tomato_watering_temporal_extratrees.joblib`
- `reports/tomato_watering_temporal_evaluation.json`

To request a different validation recall target:

```powershell
.\.venv\Scripts\python.exe train_temporal_model.py --target-recall 0.90
```

The 2025 test metrics are the final check; do not use them to tune the threshold.

## ANN training workflow

To train the ANN model and evaluate it on the real 2025 holdout:

```powershell
.\.venv\Scripts\python.exe train_ann_model.py
```

This uses the same causal sensor trend features and temporal split as the Extra Trees workflow. It trains on a balanced sample from 2023 and early 2024, selects the alert threshold on later 2024 data, and tests on untouched 2025 data. Outputs are saved to `models/tomato_watering_ann_temporal.joblib` and `reports/tomato_watering_ann_temporal_evaluation.json`.

## Human-reviewed ANN advisory

The ANN can show an advisory for the newest sensor reading. It does not control or actuate the valve. Provide a CSV containing sensor history with `timestamp`, `line`, `humidity`, `temperature`, and `electrical_conductivity` columns:

```powershell
.\.venv\Scripts\python.exe ann_advisory.py --input path\to\sensor_history.csv
```

The script prints the model score and advisory in Sinhala, then reminds the operator to check soil moisture and the machine before acting. Treat the alert as experimental because the 2025 evaluation still has missed events and false alerts.

## Moisture-based control recommendation

`moisture_rule.py` provides a separate two-threshold recommendation: start watering below a calibrated dry limit and stop above a calibrated wet limit. The thresholds are required inputs because the correct values depend on the soil and sensor calibration. This script prints a recommendation only; it is not connected to valve hardware.

```powershell
.\.venv\Scripts\python.exe moisture_rule.py --moisture 28 --start-below 25 --stop-above 35
```

The numbers above are only an example of command syntax. Calibrate both limits for the actual soil and sensor before using the recommendation.

To replay a sensor-history CSV and print a recommendation at 30-minute intervals, provide `timestamp` and `humidity` columns:

```powershell
.\.venv\Scripts\python.exe moisture_rule.py --input path\to\sensor_history.csv --start-below 25 --stop-above 35
```
