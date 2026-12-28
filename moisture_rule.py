"""Hysteresis moisture rule that recommends a valve state without driving hardware."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recommend watering from a calibrated moisture reading; does not actuate a valve."
    )
    parser.add_argument("--moisture", type=float,
                        help="Current sensor moisture reading in the sensor's own unit")
    parser.add_argument("--start-below", type=float, required=True,
                        help="Calibrated dry threshold at which watering should start")
    parser.add_argument("--stop-above", type=float, required=True,
                        help="Calibrated wet threshold at which watering should stop")
    parser.add_argument("--currently-watering", action="store_true",
                        help="Tell the rule the valve is currently open")
    parser.add_argument("--input", type=Path,
                        help="Optional CSV of readings to replay; requires timestamp and humidity columns")
    args = parser.parse_args()

    if args.input is None and args.moisture is None:
        parser.error("Provide --moisture or --input.")

    if args.start_below >= args.stop_above:
        parser.error("--start-below must be less than --stop-above for a moisture-percent sensor.")

    state = bool(args.currently_watering)
    if args.input:
        readings = pd.read_csv(args.input)
        if not {"timestamp", "humidity"}.issubset(readings.columns):
            parser.error("Input CSV needs timestamp and humidity columns.")
        readings["timestamp"] = pd.to_datetime(readings["timestamp"], utc=True, errors="coerce")
        readings["humidity"] = pd.to_numeric(readings["humidity"], errors="coerce")
        readings = readings.dropna(subset=["timestamp", "humidity"]).sort_values("timestamp")
        if readings.empty:
            parser.error("Input CSV has no usable sensor readings.")
        readings = readings.set_index("timestamp").resample("30min")["humidity"].last().dropna()
        for timestamp, moisture in readings.items():
            if state and moisture >= args.stop_above:
                state = False
            elif not state and moisture <= args.start_below:
                state = True
            action = "වතුර දෙන්න" if state else "valve එක වසා තබන්න"
            print(f"{timestamp.isoformat()} | තෙතමනය {moisture:g} | නිර්දේශය: {action}")
    else:
        if state:
            state = args.moisture < args.stop_above
        else:
            state = args.moisture <= args.start_below
        action = "වතුර දෙන්න" if state else "valve එක වසා තබන්න"
        print(f"තෙතමන කියවීම: {args.moisture:g}")
        print(f"නිර්දේශය: {action}")
    print("මෙය පාලන නිර්දේශයක් පමණයි; hardware valve එකට සම්බන්ධ වී නැහැ.")


if __name__ == "__main__":
    main()
