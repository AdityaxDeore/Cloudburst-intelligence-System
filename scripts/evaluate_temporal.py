"""Evaluate a saved binary classifier on a separate future-period holdout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def get_timestamps(frame: pd.DataFrame, timestamp_column: str = "datetime") -> pd.Series:
    """Return UTC timestamps from a timestamp field or date-part columns."""
    if timestamp_column in frame.columns:
        values = pd.to_datetime(frame[timestamp_column], errors="coerce", utc=True)
    else:
        required = {"year", "month", "day", "hour"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(
                f"Need '{timestamp_column}' or date-part columns: "
                f"{', '.join(sorted(missing))}."
            )
        values = pd.to_datetime(
            {
                "year": frame["year"],
                "month": frame["month"],
                "day": frame["day"],
                "hour": frame["hour"],
            },
            errors="coerce",
            utc=True,
        )

    if values.isna().any():
        raise ValueError("The holdout contains missing or invalid timestamps.")
    return values


def validate_temporal_holdout(
    frame: pd.DataFrame,
    training_end_date: str | pd.Timestamp,
    timestamp_column: str = "datetime",
) -> pd.Series:
    """Reject rows that overlap the training period and return sorted times."""
    if frame.empty:
        raise ValueError("The future-period holdout is empty.")

    timestamps = get_timestamps(frame, timestamp_column)
    cutoff = pd.to_datetime(training_end_date, errors="raise", utc=True)
    if not (timestamps > cutoff).all():
        earliest = timestamps.min().isoformat()
        raise ValueError(
            "Temporal holdout leakage: every test timestamp must be strictly "
            f"later than training end {cutoff.isoformat()}; earliest row is {earliest}."
        )
    return timestamps.sort_values()


def calibration_summary(
    y_true: np.ndarray,
    y_probability: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Calculate Brier score, log loss, and equal-width-bin ECE."""
    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    y_probability = np.asarray(y_probability, dtype=float).reshape(-1)

    if y_true.size == 0 or y_true.size != y_probability.size:
        raise ValueError("Labels and probabilities must be non-empty and equally sized.")
    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Labels must contain only binary values 0 and 1.")
    if not np.isfinite(y_probability).all() or ((y_probability < 0) | (y_probability > 1)).any():
        raise ValueError("Predicted probabilities must be finite values in [0, 1].")
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1.")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, Any]] = []
    ece = 0.0

    for index in range(n_bins):
        lower, upper = float(edges[index]), float(edges[index + 1])
        if index == n_bins - 1:
            mask = (y_probability >= lower) & (y_probability <= upper)
        else:
            mask = (y_probability >= lower) & (y_probability < upper)

        count = int(mask.sum())
        if count:
            mean_prediction = float(y_probability[mask].mean())
            observed_rate = float(y_true[mask].mean())
            gap = abs(mean_prediction - observed_rate)
            ece += (count / y_true.size) * gap
        else:
            mean_prediction = None
            observed_rate = None
            gap = None

        bins.append(
            {
                "lower": lower,
                "upper": upper,
                "count": count,
                "mean_predicted_probability": mean_prediction,
                "observed_positive_rate": observed_rate,
                "absolute_gap": gap,
            }
        )

    return {
        "brier_score": float(brier_score_loss(y_true, y_probability)),
        "log_loss": float(log_loss(y_true, y_probability, labels=[0, 1])),
        "expected_calibration_error": float(ece),
        "bin_count": n_bins,
        "bins": bins,
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_probability: np.ndarray,
    classification_threshold: float = 0.5,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Return classification and probability-calibration metrics."""
    if not 0.0 <= classification_threshold <= 1.0:
        raise ValueError("classification_threshold must be between 0 and 1.")

    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    y_probability = np.asarray(y_probability, dtype=float).reshape(-1)
    if y_true.size == 0 or y_true.size != y_probability.size:
        raise ValueError("Labels and probabilities must be non-empty and equally sized.")
    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Labels must contain only binary values 0 and 1.")

    predictions = (y_probability >= classification_threshold).astype(int)
    matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())

    return {
        "classification_threshold": classification_threshold,
        "sample_count": int(y_true.size),
        "positive_count": int((y_true == 1).sum()),
        "negative_count": int((y_true == 0).sum()),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": (
            float(roc_auc_score(y_true, y_probability))
            if np.unique(y_true).size == 2
            else None
        ),
        "confusion_matrix_labels_0_1": matrix.tolist(),
        "confusion_matrix_counts": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "calibration": calibration_summary(y_true, y_probability, n_bins=n_bins),
    }


def evaluate_model(
    model: Any,
    frame: pd.DataFrame,
    training_end_date: str,
    timestamp_column: str = "datetime",
    classification_threshold: float = 0.5,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Validate time separation and evaluate a persisted sklearn estimator."""
    timestamps = validate_temporal_holdout(
        frame,
        training_end_date=training_end_date,
        timestamp_column=timestamp_column,
    )
    if "label" not in frame.columns:
        raise ValueError("The holdout CSV must contain a binary 'label' column.")

    feature_names = getattr(model, "feature_names_in_", None)
    if feature_names is None:
        raise ValueError(
            "The saved model does not expose feature_names_in_. Use a model "
            "trained with named DataFrame columns or provide a feature schema."
        )

    features = list(feature_names)
    missing = [column for column in features if column not in frame.columns]
    if missing:
        raise ValueError(f"Holdout CSV is missing model features: {', '.join(missing)}")

    labels = pd.to_numeric(frame["label"], errors="raise").astype(int).to_numpy()
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("The 'label' column must contain only binary values 0 and 1.")

    if not hasattr(model, "predict_proba"):
        raise ValueError("The saved model must implement predict_proba().")

    classes = list(getattr(model, "classes_", []))
    if 1 not in classes:
        raise ValueError("The saved classifier has no positive class with label 1.")
    probabilities = model.predict_proba(frame[features])[:, classes.index(1)]

    results = evaluate_predictions(
        labels,
        probabilities,
        classification_threshold=classification_threshold,
        n_bins=n_bins,
    )
    results["temporal_holdout"] = {
        "training_end_date_utc": pd.to_datetime(training_end_date, utc=True).isoformat(),
        "holdout_start_utc": timestamps.min().isoformat(),
        "holdout_end_utc": timestamps.max().isoformat(),
        "strictly_after_training_end": True,
    }
    results["features"] = features
    return results


def render_markdown_report(results: dict[str, Any], model_path: str) -> str:
    """Render machine-readable metrics as a concise Markdown report."""
    calibration = results["calibration"]
    cm = results["confusion_matrix_labels_0_1"]
    auc_text = (
        "not defined (one class only)"
        if results["roc_auc"] is None
        else f"{results['roc_auc']:.4f}"
    )
    lines = [
        "# Future-period model evaluation",
        "",
        f"- Model: {model_path}",
        f"- Holdout period: {results['temporal_holdout']['holdout_start_utc']} to "
        f"{results['temporal_holdout']['holdout_end_utc']}",
        f"- Latest training timestamp: {results['temporal_holdout']['training_end_date_utc']}",
        f"- Samples: {results['sample_count']} "
        f"({results['positive_count']} positive, {results['negative_count']} negative)",
        f"- Classification threshold: {results['classification_threshold']:.3f}",
        "",
        "## Classification metrics",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Accuracy | {results['accuracy']:.4f} |",
        f"| Precision | {results['precision']:.4f} |",
        f"| Recall | {results['recall']:.4f} |",
        f"| F1 | {results['f1']:.4f} |",
        f"| ROC-AUC | {auc_text} |",
        "",
        "Confusion matrix (rows = actual 0/1, columns = predicted 0/1):",
        "",
        f"~~~text\n{cm[0]}\n{cm[1]}\n~~~",
        "",
        "## Probability calibration",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Brier score (lower is better) | {calibration['brier_score']:.6f} |",
        f"| Log loss (lower is better) | {calibration['log_loss']:.6f} |",
        f"| Expected calibration error, {calibration['bin_count']} equal-width bins | "
        f"{calibration['expected_calibration_error']:.6f} |",
        "",
        "Calibration bins:",
        "",
        "| Predicted range | Samples | Mean predicted | Observed positive rate |",
        "| --- | ---: | ---: | ---: |",
    ]
    for item in calibration["bins"]:
        predicted = (
            "—" if item["mean_predicted_probability"] is None
            else f"{item['mean_predicted_probability']:.4f}"
        )
        observed = (
            "—" if item["observed_positive_rate"] is None
            else f"{item['observed_positive_rate']:.4f}"
        )
        lines.append(
            f"| [{item['lower']:.1f}, {item['upper']:.1f}] | "
            f"{item['count']} | {predicted} | {observed} |"
        )

    lines.extend(
        [
            "",
            "> This report is meaningful only if the CSV is an untouched future-period "
            "holdout and the supplied training cutoff is accurate. The script can verify "
            "timestamps are later than the cutoff; it cannot prove the file was never "
            "used during model development.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="CSV containing only future holdout rows.")
    parser.add_argument("--model", default="model/stacking_cloudburst_model.pkl")
    parser.add_argument("--training-end-date", required=True, help="Latest training timestamp/date.")
    parser.add_argument("--timestamp-column", default="datetime")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--output-dir", default="reports")
    args = parser.parse_args()

    data_path = Path(args.data)
    model_path = Path(args.model)
    if not data_path.is_file():
        raise FileNotFoundError(f"Holdout CSV not found: {data_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {model_path}")

    frame = pd.read_csv(data_path)
    model = joblib.load(model_path)
    results = evaluate_model(
        model,
        frame,
        training_end_date=args.training_end_date,
        timestamp_column=args.timestamp_column,
        classification_threshold=args.threshold,
        n_bins=args.bins,
    )
    results["input_csv"] = str(data_path)
    results["model_path"] = str(model_path)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = model_path.stem
    json_path = output_dir / f"{stem}-temporal-evaluation.json"
    markdown_path = output_dir / f"{stem}-temporal-evaluation.md"
    json_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown_report(results, str(model_path)), encoding="utf-8")

    print(f"Evaluation JSON: {json_path}")
    print(f"Evaluation report: {markdown_path}")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall: {results['recall']:.4f}")
    print(f"Brier score: {results['calibration']['brier_score']:.6f}")
    print(f"Log loss: {results['calibration']['log_loss']:.6f}")
    print(
        "Expected calibration error: "
        f"{results['calibration']['expected_calibration_error']:.6f}"
    )


if __name__ == "__main__":
    main()
