# Feature contract

Every model input in CloudBurst is defined in one place:
[`src/prediction/feature_contract.py`](../src/prediction/feature_contract.py).
The training scripts select their columns from these schemas, and the dashboard
builds every model input through the shared builders. The main prediction, the
watchlist and the forecast lead-time scan therefore cannot drift apart. This
page documents the contract. If the page and the code ever disagree, the code
wins, and the tests in `tests/test_feature_contract.py` should catch the
difference.

## Model families

| Schema | Family / version | Shape | Training script | Artifacts |
|---|---|---|---|---|
| `TABULAR_V1` | `cloudburst-tabular` v1 | 16 named columns | `src/training/train_rf.py` | `rf_cloudburst_model.pkl`, `xgb_cloudburst_model.pkl`, `stacking_cloudburst_model.pkl` |
| `BASIC_V1` | `cloudburst-basic` v1 | first 7 tabular columns | `src/training/cloudburst_train_balanced.py` | `cloudburst_model.pkl` (legacy, not used by the dashboard) |
| `RAINFALL_SEQUENCE_V1` | `rainfall-sequence` v1 | `(samples, 4, 1)` after scaling | `src/training/train_lstm.py` | `cloudburst_lstm_model.keras`, `lstm_scaler.pkl` |

The families differ because the models genuinely take different inputs. The
tree models take named tabular columns. The LSTM takes a short rainfall
sequence through its own MinMax scaler.

## `cloudburst-tabular` v1

Columns, in this exact order:

| # | Column | Dashboard label | Unit | Valid values | Meaning |
|---|---|---|---|---|---|
| 1 | `Latitude` | Latitude | degrees | -90 to 90 | Location latitude (WGS84) |
| 2 | `Longitude` | Longitude | degrees | -180 to 180 | Location longitude (WGS84) |
| 3 | `precip_hour` | Precip (1hr) | mm/h | ≥ 0 | Rainfall in the current hour |
| 4 | `year` | Year | - | whole number, 1900 to 2200 | Calendar year of the prediction hour |
| 5 | `month` | Month | - | whole number, 1 to 12 | Month of the prediction hour |
| 6 | `day` | Day | - | whole number, 1 to 31 | Day of month of the prediction hour |
| 7 | `hour` | Hour | - | whole number, 0 to 23 | Hour of day of the prediction hour |
| 8 | `rain_lag1` | Lag 1hr | mm/h | ≥ 0 | Rainfall one hour earlier |
| 9 | `rain_lag2` | Lag 2hr | mm/h | ≥ 0 | Rainfall two hours earlier |
| 10 | `rain_lag3` | Lag 3hr | mm/h | ≥ 0 | Rainfall three hours earlier |
| 11 | `humidity` | Humidity | % | 0 to 100 | Relative humidity |
| 12 | `pressure` | Pressure | hPa | 300 to 1100 | Surface pressure |
| 13 | `wind` | Wind | m/s | ≥ 0 | Wind speed |
| 14 | `temp` | Temp | °C | -90 to 60 | Air temperature |
| 15 | `pressure_delta` | Pressure Drop | hPa/3h | finite | Pressure now minus 3 hours ago |
| 16 | `humidity_delta` | Humidity Spike | %/3h | -100 to 100 | Humidity now minus 3 hours ago |

The ranges reject physically impossible or mis-unit values, such as humidity
of 120, an `hour` of 24, or pressure in kPa. They are not limits of what the
models have seen.

`cloudburst-basic` v1 is columns 1 to 7 of this table.

### Where the values come from at inference time

- **Weather columns:** taken from the dashboard `wx` dict built by
  `src/weather/service.py`. That module already converts provider units: wind
  arrives in m/s, pressure in hPa and humidity in %.
- **Date columns:** taken from the prediction timestamp.
- **Rainfall lags:** taken from the recent hourly history, as
  `split_rainfall_history()` describes. Missing earlier hours are 0.
- **Watchlist:** a location has no stored rainfall history, so its lags are 0,
  and it uses its own saved coordinates.
- **Lead-time scan:** for each forecast hour, the scan builds a row whose date
  columns come from `now + timedelta(hours=i + 1)`.

## `rainfall-sequence` v1 (LSTM)

- Four hourly rainfall values in mm/h, **oldest first**:
  `[rain_lag3, rain_lag2, rain_lag1, precip_hour]`.
- The builder checks the raw sequence: shape `(samples, 4)`, numeric,
  finite, and ≥ 0.
- It then scales it with the saved `lstm_scaler.pkl` (a MinMax scaler fitted
  on 4 columns) and reshapes it to `(samples, 4, 1)`, the LSTM's input shape.
- `lstm_input()` refuses a scaler fitted on a different number of columns, and
  a scaler that returns a different shape.

## Validation rules

All model inputs are built by `tabular_features()` /
`tabular_features_from_weather()` and `rainfall_sequence()` / `lstm_input()`.
These builders validate before any `predict_proba()` or LSTM call:

- **Columns:** no missing, extra, duplicated or reordered columns. The error
  names each one.
- **Types:** values must be numeric (int or float). Strings, objects and
  booleans are rejected.
- **Missing values:** `None`, `NaN` and `±inf` are rejected. The training data
  has no missing values: `prepare_ml_data.py` drops incomplete rows. So the
  contract rejects missing values instead of imputing them.
- **Ranges:** each column must fall within the valid values in the table
  above.

All problems in a row are reported together in one `FeatureContractError`.

In the dashboard:
- **Main prediction:** invalid inputs stop the page with an error that names
  the location and lists the problems.
- **Watchlist:** a location with invalid inputs is skipped with a warning.
- **Lead-time scan:** the scan stops at the first invalid forecast hour.

## Model compatibility checks at load time

After the models load, `screen_loaded_models()` compares each artifact with
its contract:

- **scikit-learn / XGBoost models:** the check compares `feature_names_in_`
  with the schema, including order. If a model doesn't record feature names
  but does record `n_features_in_`, only the feature count is compared.
- **LSTM:** the check compares the model's `input_shape` with `(4, 1)` and the
  scaler's `n_features_in_` with 4.

Each artifact gets one of three outcomes:

| Outcome | Meaning | What the dashboard does |
|---|---|---|
| `ok` | Metadata matches the contract | Uses the model |
| `unverified` | The artifact records no usable metadata | Uses the model and logs it to the console |
| `mismatch` | Different names, order, count or shape | Random Forest (required): stops with a clear error. XGBoost, stacking or LSTM (optional): disabled, with a sidebar warning. If either the LSTM model or its scaler fails, both are disabled. |

The artifacts currently in `model/` match the contract. The tests read their
metadata directly, and the LSTM's input shape is read from the `.keras`
config, so TensorFlow is not needed for the tests.

`stacking_cloudburst_model.pkl` was pickled with an older scikit-learn, and
current scikit-learn releases cannot unpickle it. This is not related to the
contract. The dashboard already falls back to running without the stacking
model when it fails to load, and the stacking artifact test is skipped with
that reason.

## Changing the contract (migration)

Changing a feature's name, order, unit or meaning, or adding or removing one,
is a breaking change for every artifact in that family:

1. Edit the schema in `feature_contract.py` and bump its `version`. If the old
   artifacts must keep working during the transition, add the new schema next
   to the old one.
2. Retrain the affected models with the scripts listed above. They read their
   columns from the schema, so the artifact records the new
   `feature_names_in_`.
3. Update this page and `tests/test_feature_contract.py`.
4. An artifact trained on an older contract will no longer pass the load-time
   check. An optional model is disabled, with a sidebar warning. A Random
   Forest stops the dashboard with an error. In neither case is a model fed
   misaligned inputs.

## Known limitations

- **Synthetic training features:** `train_rf.py` generates the humidity,
  pressure, wind, temperature and 3-hour change features synthetically (see
  [model-validation.md](model-validation.md)). Their units in this contract
  describe what the dashboard supplies at inference. The synthetic training
  distributions only approximate those units.
- **Lead-time scan date parts:** the scan previously computed the forecast
  hour as `now.hour + i + 1`, so `hour` could reach 34, outside the 0 to 23
  range the models were trained on. The date parts now come from a real
  timestamp. For forecast hours past midnight, this changes the scan's inputs
  to valid values.
- **Watchlist rainfall history:** watchlist locations have no stored history,
  so their rainfall lags are 0. That is unchanged and is tracked separately
  (#21).
