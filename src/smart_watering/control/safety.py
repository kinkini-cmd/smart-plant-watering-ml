"""Safety interlocks for the Smart Plant Watering system.

Provides validation and safety checks before any pump actuation is permitted.
All checks must pass before the pump controller may consider activation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

# Acceptable sensor ranges for the Smart Plant Watering system.
SENSOR_RANGES = {
    "humidity": (0.0, 100.0),
    "temperature": (-10.0, 60.0),
    "electrical_conductivity": (0.0, 5.0),
    "air_humidity": (0.0, 100.0),
    "rainfall_mm": (0.0, 100.0),
    "light_intensity_lux": (0.0, 100000.0),
    "days_since_last_watering": (0.0, 30.0),
}


@dataclass
class SafetyResult:
    safe: bool
    reason: str | None = None
    failed_checks: list[str] | None = None


def validate_sensor_reading(reading: dict) -> SafetyResult:
    """Check that all numeric sensor values fall within physically valid ranges."""
    failed = []
    for col, (lo, hi) in SENSOR_RANGES.items():
        val = reading.get(col)
        if val is None:
            continue
        try:
            v = float(val)
        except (TypeError, ValueError):
            failed.append(f"{col}: non-numeric value {val!r}")
            continue
        if not math.isfinite(v):
            failed.append(f"{col}: non-finite value {v}")
            continue
        if v < lo or v > hi:
            failed.append(f"{col}: {v} outside valid range [{lo}, {hi}]")
    if failed:
        return SafetyResult(safe=False, reason="Invalid sensor reading(s): " + "; ".join(failed),
                            failed_checks=failed)
    return SafetyResult(safe=True)


def check_prediction_confidence(probability: float, min_confidence: float = 0.60) -> SafetyResult:
    """Ensure the model prediction is confident enough to act on."""
    confidence = max(probability, 1.0 - probability)
    if confidence < min_confidence:
        return SafetyResult(
            safe=False,
            reason=f"Prediction confidence {confidence:.2f} below minimum {min_confidence:.2f}",
            failed_checks=["low_confidence"],
        )
    return SafetyResult(safe=True)


def check_rate_limit(last_activation_ms: int | None,
                      now_ms: int,
                      min_interval_ms: int = 30 * 60 * 1000) -> SafetyResult:
    """Prevent pump activation more frequently than the minimum interval."""
    if last_activation_ms is None:
        return SafetyResult(safe=True)
    elapsed = now_ms - last_activation_ms
    if elapsed < min_interval_ms:
        return SafetyResult(
            safe=False,
            reason=f"Rate limit: {elapsed / 1000:.0f}s since last activation, "
                   f"minimum {min_interval_ms / 1000:.0f}s required",
            failed_checks=["rate_limit"],
        )
    return SafetyResult(safe=True)


def all_checks_pass(*results: SafetyResult) -> SafetyResult:
    """Combine multiple safety results; passes only if all pass."""
    for r in results:
        if not r.safe:
            return r
    return SafetyResult(safe=True)
