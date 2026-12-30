"""Build candidate supervised examples for water-quantity regression.

The meter unit/scale must be verified against the source hardware before the
candidate target can be treated as liters or cubic meters.
"""
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("data/external/tomato_benchmark_source") / "IoT Dataset from an Evolving Tomato Cultivation Te"
OUT = Path("data/processed/watering_quantity_candidates.csv")
MAX_SENSOR_AGE_MS = 120 * 60 * 1000
MAX_METER_SPAN_MS = 60 * 60 * 1000


def main() -> None:
    examples = []
    counts = {}
    for year in (2023, 2024, 2025):
        folder = ROOT / str(year)
        soil = pd.read_csv(folder / f"soil{year}.csv")
        meter = pd.read_csv(folder / f"water_meter{year}.csv")
        valve_file = "water_valve" if year == 2023 else "valve_controller"
        valve = pd.read_csv(folder / f"{valve_file}{year}.csv")

        soil["ts_generation"] = pd.to_numeric(soil["ts_generation"], errors="coerce")
        soil = soil.dropna(subset=["ts_generation", "line"])
        soil["timestamp"] = pd.to_datetime(soil["ts_generation"], unit="ms", utc=True)
        soil = soil.groupby(["line", "timestamp"], as_index=False).agg(
            sensor_ms=("ts_generation", "first"),
            humidity=("humidity", "mean"),
            temperature=("temperature", "mean"),
            electrical_conductivity=("electrical_conductivity", "mean"),
        )

        meter["ts_generation"] = pd.to_numeric(meter["ts_generation"], errors="coerce")
        meter["current_volume"] = pd.to_numeric(meter["current_volume"], errors="coerce")
        meter = meter.dropna(subset=["ts_generation", "line", "current_volume"])
        valve["ts_generation"] = pd.to_numeric(valve["ts_generation"], errors="coerce")
        valve["valve_state"] = pd.to_numeric(valve["valve_state"], errors="coerce")
        valve = valve.dropna(subset=["ts_generation", "line", "valve_state"])

        seen = valid = 0
        for line, events in valve.groupby("line"):
            events = events.sort_values("ts_generation").copy()
            state = events["valve_state"]
            events["opened"] = (state == 1) & (state.shift().fillna(0) == 0)
            events["closed"] = (state == 0) & (state.shift().fillna(1) == 1)
            opens = events.loc[events["opened"], "ts_generation"].to_numpy()
            closes = events.loc[events["closed"], "ts_generation"].to_numpy()
            s = soil[soil["line"] == line].sort_values("ts_generation" if "ts_generation" in soil else "timestamp")
            # Sensor aggregation above retains timestamp; use its millisecond form for as-of matching.
            if s.empty:
                continue
            s = s.copy()
            m = meter[meter["line"] == line].sort_values("ts_generation")
            mt = m["ts_generation"].to_numpy()
            mv = m["current_volume"].to_numpy(dtype=float)

            for opened_ms in opens:
                close_index = np.searchsorted(closes, opened_ms, side="right")
                if close_index >= len(closes):
                    continue
                closed_ms = closes[close_index]
                seen += 1
                i0 = np.searchsorted(mt, opened_ms, side="right") - 1
                i1 = np.searchsorted(mt, closed_ms, side="left")
                if i0 < 0 or i1 >= len(mt) or mt[i1] - mt[i0] > MAX_METER_SPAN_MS:
                    continue
                volume_delta = mv[i1] - mv[i0]
                if not np.isfinite(volume_delta) or volume_delta < 0:
                    continue
                prior = s[s["sensor_ms"] <= opened_ms]
                if prior.empty:
                    continue
                sensor = prior.iloc[-1]
                age_ms = opened_ms - sensor["sensor_ms"]
                if age_ms < 0 or age_ms > MAX_SENSOR_AGE_MS:
                    continue
                examples.append({
                    "season": year,
                    "line": line,
                    "watering_started_at": pd.to_datetime(opened_ms, unit="ms", utc=True),
                    "watering_stopped_at": pd.to_datetime(closed_ms, unit="ms", utc=True),
                    "sensor_timestamp": sensor["timestamp"],
                    "sensor_age_minutes": age_ms / 60000,
                    "humidity": sensor["humidity"],
                    "temperature": sensor["temperature"],
                    "electrical_conductivity": sensor["electrical_conductivity"],
                    "meter_volume_delta_raw": volume_delta,
                    "target_unit_verified": False,
                })
                valid += 1
        counts[year] = {"valve_open_events": seen, "matched_candidates": valid}

    result = pd.DataFrame(examples)
    if not result.empty:
        result = result.sort_values(["season", "line", "watering_started_at"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT, index=False)
    print("output", OUT, "candidate_rows", len(result))
    print(pd.DataFrame(counts).T.to_string())
    if not result.empty:
        print("raw target summary")
        print(result.groupby("season").meter_volume_delta_raw.agg(["count", "median", "mean", "max"]).round(3).to_string())
    print("TARGET CAUTION: meter volume unit/scale remains unverified; do not train a quantity model yet.")


if __name__ == "__main__":
    main()
