# 🌩️ CloudBurst Intelligence System

CloudBurst is a research prototype that explores rainfall-risk indicators for parts of Uttarakhand using satellite-derived precipitation data, weather APIs, machine-learning models, and a Streamlit dashboard.

> **Advisory only — not an official warning system.** The application does not issue official weather warnings, evacuation orders, or verified route guidance. It must not be used as the sole basis for safety, travel, resource-deployment, or evacuation decisions. Check current India Meteorological Department (IMD) bulletins and follow instructions from the competent State/District Disaster Management Authority.

## What the prototype does

- Loads available Random Forest, XGBoost, Stacking, and Attention-LSTM model artifacts.
- Combines available model outputs with hand-written weather heuristics into a 0–100 **model risk index**.
- Displays the index in four dashboard bands and stores prediction history locally.
- Reads weather inputs from configured WeatherAPI/Open-Meteo sources.
- Generates manually reviewed advisory message drafts. A model score never triggers email or SMS automatically.

The displayed 0–100 value is a heuristic score, **not a calibrated probability**. Model disagreement is also displayed as an agreement indicator; it is not a statistical confidence interval.

## Risk bands

The shared mapping is implemented in src/prediction/risk_utils.py and boundary-tested in tests/test_risk.py.

| Model risk index | Display band |
| --- | --- |
| 0–40 inclusive | LOW |
| Greater than 40 through 65 inclusive | MODERATE |
| Greater than 65 through 85 inclusive | HIGH |
| Greater than 85 through 100 | SEVERE |

The boundaries are strict at 40, 65, and 85: exactly 40 is LOW, exactly 65 is MODERATE, and exactly 85 is HIGH. They are retained only to preserve the existing dashboard's display grouping, not because a validation study selected them. They have no operational or official disaster-management basis.

The dashboard currently combines model-derived scores and rule-based heuristics (nominally 60% model output and 40% rule score). A hard-coded score floor is also applied when rainfall exceeds 150 mm and humidity exceeds 90%. Consequently, the final index should not be interpreted as a probability that a cloudburst will occur.

## Validation status

The committed metric JSON files are historical experiment outputs, not an independent future-period validation. The training scripts resample positive examples before splitting, generate some weather features synthetically, and use random or coordinate-sorted splits. The simulated-noise metrics include artificial feature perturbations and label flips. These results do not establish real-world precision, recall, warning lead time, or probability calibration.

The raw GPM/CSV training dataset is not included in this repository. The exact date coverage of the local source files therefore cannot be independently established from this checkout. There is currently no verified temporal holdout report and no stored Brier score, log loss, or expected calibration error. A future operational cutoff would require an event-matched temporal holdout, calibration assessment, and a pre-registered analysis of false-negative versus false-positive costs; the current display bands are not such a cutoff.

See docs/model-validation.md for limitations. Once an untouched future-period dataset is available, the reproducible evaluator can generate the requested report:

~~~bash
python scripts/evaluate_temporal.py \
  --data /path/to/untouched_future_holdout.csv \
  --model model/stacking_cloudburst_model.pkl \
  --training-end-date YYYY-MM-DD
~~~

The holdout file must contain only records later than the model's actual training end date, the binary label column, a timestamp (or year, month, day, and hour columns), and the exact feature columns expected by the selected saved model. Do not use a dataset that was sampled, oversampled, or used during model fitting.

## Geographic and lead-time limits

- The preprocessing scripts use different approximate Uttarakhand bounding boxes. The checked-in variants include latitude 28.5–31.5°N and longitude ranges of 77.0–81.0°E or 77.5–81.5°E. They are rectangular extraction windows, not validated administrative or hazard boundaries.
- The HDF5 and prepared CSV input files are external/local data and are not committed here. Exact temporal coverage and completeness depend on the files supplied by the operator.
- Satellite precipitation products are gridded estimates. They do not provide street-level conditions, local drainage, river-stage measurements, or verified slope/road status.
- The dashboard may scan up to 12 forecast hours when a stacking model and hourly forecast inputs are available. It reports an internal screening signal when a forecast score exceeds 75; this lead time has not been validated against an independent event set.
- The prototype has not been validated across all Himalayan regions, elevations, seasons, or extreme-event types.

Dashboard route labels, assembly-point examples, population figures, and response scenarios are not verified operational information and are not presented as movement instructions. The system does not determine whether anyone should evacuate.

## Local setup

### 1. Clone and create an environment

~~~bash
git clone https://github.com/Nandaninaulaa/Cloudburst-intelligence-System.git
cd Cloudburst-intelligence-System
python -m venv .venv
~~~

Activate the environment:

~~~bash
# Windows
.venv\Scripts\activate

# Linux/macOS
source .venv/bin/activate
~~~

### 2. Install dependencies

~~~bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
~~~

### 3. Configure optional services

Copy .env.example to .env and add only the credentials you intend to use. Never commit secrets. Email/SMS sending is a manual action and generated drafts are labelled as non-official advisories.

### 4. Run the dashboard

~~~bash
streamlit run src/prediction/app.py
~~~

The dashboard expects compatible model artifacts under model/. The features each model family expects (names, order, units and the LSTM sequence shape) are defined once in `src/prediction/feature_contract.py` and documented in [docs/feature-contract.md](docs/feature-contract.md); artifacts are checked against it when the dashboard loads them. Some datasets and model artifacts are not reproducible from this repository alone; obtain the exact training/evaluation data and model versions before attempting to reproduce historical scores.

## Tests

~~~bash
python -m pytest -q
~~~

The tests cover the strict risk-band boundaries, invalid score inputs, shared agent thresholds, and advisory-only agent outputs.

## Local Database Storage

Prediction history and the watchlist are stored in a local SQLite database —
no account, server, or cloud sync is involved.

- Default file: `data/prediction_history.sqlite3`, created automatically on
  first use, next to the other local runtime state.
- Override the location with the `PREDICTION_DB_PATH` environment variable.
- The database is created on first use and survives app restarts. Clearing
  the prediction log (Tab 5) removes history rows only and never clears the
  watchlist.
- Storage is local to the machine running the dashboard. It is not synced
  between machines and is not safe for concurrent multi-user writes.

## Project structure

~~~text
.
├── docs/model-validation.md
├── model/                 # Saved model artifacts and historical metric JSON
├── scripts/evaluate_temporal.py
├── src/
│   ├── prediction/        # Streamlit app, agents, shared risk bands
│   ├── preprocessing/     # GPM extraction and feature preparation
│   └── training/          # Historical training scripts
└── tests/
~~~

## Important operational note

Use official forecasts and instructions from IMD and the competent local disaster-management authorities. Do not use the prototype's score, generated message, sample route data, or estimated lead time as an official warning, evacuation instruction, or assurance of safety.
