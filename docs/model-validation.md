# Model validation, calibration, and operational limitations

## Validation status: temporal calibration is not yet established

This checkout does not contain the raw HDF5 precipitation inputs or the prepared CSV used to fit the models. The files model/metrics_rf_xgb.json and model/metrics_lstm.json contain historical experiment outputs, but the repository does not contain an independent future-period holdout or calibration results. Therefore, this project cannot currently claim validated real-world precision, recall, probability calibration, or warning lead time.

The dashboard's displayed 0–100 value is a **hybrid model risk index**, not a calibrated probability. In the dashboard path, the model component is combined with a hand-written weather-rule score using a nominal 60% / 40% blend. A hard-coded floor also raises the score to at least 90 when rainfall exceeds 150 mm and relative humidity exceeds 90%. Scores produced by this combination must not be described as the probability that a cloudburst will occur.

## Current risk-band mapping

The shared mapping is implemented in src/prediction/risk_utils.py:

| Score | Display band |
| --- | --- |
| 0–40 inclusive | LOW |
| >40–65 inclusive | MODERATE |
| >65–85 inclusive | HIGH |
| >85–100 | SEVERE |

The implementation uses strict greater-than comparisons. Exactly 40 remains LOW; exactly 65 remains MODERATE; exactly 85 remains HIGH.

**Why these numbers are present:** they are retained solely for backwards-compatible grouping of the dashboard's existing 0–100 display index. They are not event-probability cutoffs, official warning levels, or action/evacuation thresholds. No empirical risk or cost rationale was recorded when they were introduced, so the current project cannot claim they are optimal or validated.

**How a future operating threshold should be selected:** first obtain an untouched, event-matched future-period holdout and calibrate raw model probabilities on separate training/validation data without using the final test period. Then pre-register the acceptable missed-event cost, false-alarm burden, and minimum recall/precision requirements with domain experts and responsible authorities. Select an operating point from the holdout precision–recall curve against those pre-registered criteria, report sensitivity across nearby cutoffs, and keep the final test untouched until the decision is fixed. The present 40/65/85 UI bands should not be promoted to operational thresholds by this prototype.

## What the historical metric artifacts show — and do not show

The checked-in metric JSON files store these *simulated-noise* results:

| Model | Confusion matrix (actual rows 0/1, predicted columns 0/1) | Precision | Recall | Accuracy | ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: |
| Random Forest | [[4193, 2], [65, 140]] | 98.6% | 68.3% | 98.5% | 84.2% |
| XGBoost | [[4193, 2], [91, 114]] | 98.3% | 55.6% | 97.9% | 77.8% |
| Stacking | [[4193, 2], [71, 134]] | 98.5% | 65.4% | 98.3% | 82.7% |
| Attention-LSTM | [[3924, 20], [63, 393]] | 95.2% | 86.2% | 98.1% | 93.4% |

The artifacts also contain clean-set results near 100% for several classifiers. Those clean figures should **not** be interpreted as evidence of production performance. The historical scripts have important evaluation limitations:

1. train_rf.py oversamples positive rows with replacement before creating its train/test partitions. Copies of an original positive row can therefore appear on both sides of the split.
2. The same script sorts the resampled rows by latitude/longitude and takes an 80/20 coordinate-ordered split. This is not a time-aware holdout and does not establish future-event performance.
3. The RF/XGBoost/stacking pipeline creates humidity, pressure, wind, temperature, and change features synthetically. These are not observed sensor records.
4. train_lstm.py also oversamples positive rows before a shuffled random train/test split, rather than reserving a later time period.
5. The noisy tests perturb features and flip a portion of test labels. They are synthetic stress tests, not a substitute for evaluating independent observed rainfall events.

The saved artifacts do not contain Brier score, log loss, reliability diagrams, or expected calibration error. No calibration result is reported here because none can be reproduced from the checked-in data.

## Reproducible future-period evaluation

Use scripts/evaluate_temporal.py with a separate CSV whose observations all occur strictly after the latest timestamp used to train the selected model. The input file must contain:

- a binary label column (0 = non-event, 1 = event);
- a datetime column, or year, month, day, and hour columns;
- every feature column expected by the selected saved estimator.

Example (replace the placeholder with the actual last training date):

~~~bash
python scripts/evaluate_temporal.py \
  --data /path/to/untouched_future_holdout.csv \
  --model model/stacking_cloudburst_model.pkl \
  --training-end-date YYYY-MM-DD
~~~

The script refuses empty holdouts, missing features, invalid labels, and observations at or before the stated training cutoff. It does not split or resample the supplied data. It writes a JSON artifact and a Markdown report with:

- confusion matrix, accuracy, precision, recall, F1, and ROC-AUC (when both classes are present);
- Brier score and log loss;
- expected calibration error (ECE) using ten equal-width probability bins;
- bin counts, mean predicted probability, and observed positive rate;
- holdout start/end timestamps and the supplied training cutoff.

The script can verify temporal separation from the declared cutoff, but it cannot prove that the supplied future-period file was never used during model selection. Preserve the source-data provenance and record the actual model training cutoff before treating a generated report as validation evidence.

No numerical temporal metrics are filled into this document until such an untouched dataset is supplied and the evaluator has been run.

## Dataset coverage and geographic limits

The checked-in extraction scripts show approximate Uttarakhand rectangular windows, but they are not consistent:

- extract_uttarakhand.py: 28.5–31.5°N, 77.0–81.0°E;
- extract_uttarakhand_fixed.py: 28.5–31.5°N, 77.5–81.5°E;
- cloudburst_data_extract.py: 28.7–31.5°N, 77.0–81.0°E.

These rectangles are extraction filters, not a verified administrative boundary or a complete hazard footprint. The original HDF5 files and prepared CSVs are not in the repository, so their true start/end dates, completeness, missing intervals, event counts, and spatial distribution cannot be checked from this checkout. The directory name embedded in an old local path is not a validated data-coverage period.

Satellite precipitation is gridded and cannot resolve every street, valley, drainage channel, slope, or road condition. Performance outside the approximate study window — including other Himalayan states, elevations, seasons, and weather regimes — is unknown.

## Lead-time limits

When a stacking model and hourly forecast inputs are available, the dashboard may scan up to the next 12 forecast entries and surface the first entry whose internal stacking score exceeds 75. This is a forecast-screening signal, not a measured warning lead time. There is no event-matched verification of lead-time distribution, hit rate, false-alarm rate, or missed-event rate in this repository.

## Advisory and emergency-use policy

- CloudBurst does **not** issue official alerts or warnings.
- A model band does **not** mean that evacuation is required, and a LOW band is not an all-clear.
- The app does not decide whether or where anyone should evacuate.
- Example routes, assembly points, population figures, response timelines, and resource counts are not verified operational data. Do not use them for navigation or movement decisions.
- Email/SMS drafts are generated only as advisory text and are sent only after an explicit user action. A score crossing a threshold never sends a message automatically.
- For current hazards and instructions, check the India Meteorological Department and the competent State/District Disaster Management Authority. Follow directions issued by authorized local officials.

This prototype is intended for research, experimentation, and supplementary situational awareness — not for life-safety decision-making.
