"""Shared risk-band mapping for the prototype's uncalibrated 0-100 score."""

import math

RISK_THRESHOLDS = {
    "moderate": 40.0,
    "high": 65.0,
    "severe": 85.0,
}


def risk_label(score: float) -> str:
    """Map a finite 0-100 model risk score to a display band.

    Comparisons are strict: exactly 40 is LOW, 65 is MODERATE, and 85 is HIGH.
    This is a UI category, not an official warning or calibrated probability.
    """
    try:
        value = float(score)
    except (TypeError, ValueError) as exc:
        raise ValueError("Risk score must be a finite number from 0 to 100.") from exc

    if not math.isfinite(value) or not 0.0 <= value <= 100.0:
        raise ValueError("Risk score must be a finite number from 0 to 100.")

    if value > RISK_THRESHOLDS["severe"]:
        return "SEVERE"
    if value > RISK_THRESHOLDS["high"]:
        return "HIGH"
    if value > RISK_THRESHOLDS["moderate"]:
        return "MODERATE"
    return "LOW"
