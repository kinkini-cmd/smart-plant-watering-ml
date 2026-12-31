"""Pump controller for the Smart Plant Watering system.

Implements advisory-only pump control. The pump is NEVER activated automatically
based on an unverified ML prediction. All actuation requires explicit manual
verification and passage of all safety interlocks.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

from ..predict import WateringPredictor
from .safety import (
    SafetyResult,
    all_checks_pass,
    check_prediction_confidence,
    check_rate_limit,
    validate_sensor_reading,
)

PUMP_OFF = "off"
PUMP_ON = "on"


@dataclass
class PumpDecision:
    action: str  # "on", "off", "hold"
    reason: str
    probability: float
    watering_required: bool
    water_quantity_ml: Optional[float] = None
    safety_passed: bool = False
    safety_reason: Optional[str] = None
    manual_verification_required: bool = True
    timestamp_ms: int = field(default_factory=lambda: int(time.time() * 1000))


class PumpController:
    """Controls the water pump with safety interlocks.

    Never auto-activates the pump. Requires explicit `authorized=True`
    and all safety checks to pass before considering activation.
    """

    def __init__(self, predictor: Optional[WateringPredictor] = None,
                 min_confidence: float = 0.60,
                 min_interval_ms: int = 30 * 60 * 1000) -> None:
        self.predictor = predictor or WateringPredictor()
        self.min_confidence = min_confidence
        self.min_interval_ms = min_interval_ms
        self._last_activation_ms: Optional[int] = None
        self._is_watering = False
        self._decision_history: list[PumpDecision] = []

    def decide(self, sensor_reading: dict, authorized: bool = False) -> PumpDecision:
        """Make a pump decision for a single sensor reading.

        Parameters
        ----------
        sensor_reading : dict
            IoT sensor reading with humidity, temperature, electrical_conductivity,
            timestamp, and optional extra features.
        authorized : bool
            Explicit manual authorization to actuate. The pump will never turn on
            unless this is True AND all safety checks pass.

        Returns
        -------
        PumpDecision
            The decision and supporting rationale. Never actuates hardware directly.
        """
        now_ms = int(time.time() * 1000)
        result = self.predictor.predict_single(sensor_reading)

        probability = result["probability"]
        watering_required = result["watering_required"]

        # Safety checks
        checks = [
            validate_sensor_reading(sensor_reading),
            check_prediction_confidence(probability, self.min_confidence),
            check_rate_limit(self._last_activation_ms, now_ms, self.min_interval_ms),
        ]
        safety = all_checks_pass(*checks)

        # Determine action
        if not watering_required:
            action = PUMP_OFF
            reason = "Model predicts watering is not required."
        elif not authorized:
            action = "hold"
            reason = ("Model recommends watering but manual authorization is required. "
                      "Pump will not activate without explicit authorization.")
        elif not safety.safe:
            action = "hold"
            reason = f"Safety check failed: {safety.reason}"
        else:
            action = PUMP_ON
            reason = "All checks passed. Pump authorized to activate."
            self._last_activation_ms = now_ms
            self._is_watering = True

        decision = PumpDecision(
            action=action,
            reason=reason,
            probability=probability,
            watering_required=watering_required,
            water_quantity_ml=result.get("water_quantity_ml"),
            safety_passed=safety.safe,
            safety_reason=None if safety.safe else safety.reason,
            manual_verification_required=True,
            timestamp_ms=now_ms,
        )
        self._decision_history.append(decision)
        return decision

    def stop_watering(self) -> None:
        """Mark the pump as stopped (called when moisture reaches wet threshold)."""
        self._is_watering = False

    def get_history(self) -> list[PumpDecision]:
        return list(self._decision_history)

    def is_watering(self) -> bool:
        return self._is_watering
