import numpy as np
import pandas as pd
import pytest

from scripts.evaluate_temporal import (
    calibration_summary,
    evaluate_predictions,
    validate_temporal_holdout,
)


def test_calibration_summary_reports_brier_log_loss_and_ece():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.05, 0.15, 0.85, 0.95])

    result = calibration_summary(labels, probabilities, n_bins=5)

    assert result["brier_score"] == pytest.approx(0.0125)
    assert result["log_loss"] > 0
    assert result["expected_calibration_error"] == pytest.approx(0.10)
    assert sum(item["count"] for item in result["bins"]) == 4


def test_evaluation_contains_confusion_matrix_precision_and_recall():
    result = evaluate_predictions(
        np.array([0, 0, 1, 1]),
        np.array([0.1, 0.8, 0.4, 0.9]),
        classification_threshold=0.5,
    )

    assert result["confusion_matrix_labels_0_1"] == [[1, 1], [1, 1]]
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(0.5)
    assert result["calibration"]["brier_score"] >= 0


def test_temporal_holdout_accepts_only_rows_after_training_cutoff():
    frame = pd.DataFrame(
        {
            "datetime": ["2025-07-01T00:00:00Z", "2025-07-01T01:00:00Z"],
        }
    )
    timestamps = validate_temporal_holdout(frame, "2025-06-30T23:00:00Z")
    assert timestamps.min() > pd.Timestamp("2025-06-30T23:00:00Z")


def test_temporal_holdout_rejects_overlap_with_training_period():
    frame = pd.DataFrame(
        {
            "datetime": ["2025-06-30T23:00:00Z", "2025-07-01T01:00:00Z"],
        }
    )
    with pytest.raises(ValueError, match="Temporal holdout leakage"):
        validate_temporal_holdout(frame, "2025-06-30T23:00:00Z")


def test_temporal_holdout_can_build_timestamp_from_date_parts():
    frame = pd.DataFrame(
        {
            "year": [2025],
            "month": [7],
            "day": [1],
            "hour": [12],
        }
    )
    timestamps = validate_temporal_holdout(frame, "2025-06-30")
    assert timestamps.iloc[0] == pd.Timestamp("2025-07-01T12:00:00Z")
