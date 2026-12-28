"""Show an ANN advisory for the latest sensor row; never control a valve."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from train_temporal_model import TARGET, build_features


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Show a human-reviewed ANN advisory. This script does not actuate hardware."
    )
    parser.add_argument("--input", required=True, type=Path,
                        help="CSV with timestamp, line, humidity, temperature, and electrical_conductivity history")
    parser.add_argument("--model", type=Path,
                        default=Path("models/tomato_watering_ann_temporal.joblib"))
    args = parser.parse_args()

    history = pd.read_csv(args.input)
    if "timestamp" not in history or "line" not in history:
        parser.error("Input CSV must contain timestamp and line columns.")
    if "season" not in history:
        history["season"] = pd.to_datetime(history["timestamp"], utc=True).dt.year
    # The training feature builder requires a target column for data preparation;
    # this placeholder is never passed to the model as a feature.
    if TARGET not in history:
        history[TARGET] = 0

    prepared, _ = build_features(history)
    if prepared.empty:
        parser.error("No usable sensor rows found in input CSV.")
    latest = prepared.sort_values("timestamp").iloc[[-1]]
    bundle = joblib.load(args.model)
    score = float(bundle["model"].predict_proba(latest[bundle["features"]])[:, 1][0])
    threshold = float(bundle["threshold"])

    if score >= threshold:
        print("ANN දැනුම්දීම: ඉදිරි මිනිත්තු 30 තුළ valve එක ඇරෙන්න ඉඩක් පෙනේ.")
    else:
        print("ANN දැනුම්දීම: ඉදිරි මිනිත්තු 30 තුළ valve එක ඇරීමේ ඉඩ අඩුයි.")
    print(f"ලකුණ: {score:.3f} | සීමාව: {threshold:.3f}")
    print("මේක උපදෙස් දැනුම්දීමක් පමණයි. Valve එක ස්වයංක්‍රීයව පාලනය කරන්නේ නැහැ.")
    print("භාවිතයට පෙර පසෙහි තෙතමනය සහ යන්ත්‍රයේ තත්ත්වය පරීක්ෂා කරන්න.")


if __name__ == "__main__":
    main()
