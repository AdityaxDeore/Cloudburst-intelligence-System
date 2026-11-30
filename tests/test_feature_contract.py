"""Tests for the shared training/inference feature contract (issue #32)."""

import ast
import json
import warnings
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest

from src.prediction.feature_contract import (
    BASIC_V1,
    RAINFALL_SEQUENCE_V1,
    SCHEMAS,
    TABULAR_V1,
    FeatureContractError,
    lstm_input,
    rainfall_sequence,
    screen_loaded_models,
    split_rainfall_history,
    tabular_features,
    tabular_features_from_weather,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "model"
APP = ROOT / "src" / "prediction" / "app.py"

# The column list the dashboard hard-coded before this contract existed.
LEGACY_COLUMNS = ['Latitude', 'Longitude', 'precip_hour', 'year', 'month', 'day', 'hour',
                  'rain_lag1', 'rain_lag2', 'rain_lag3', 'humidity', 'pressure', 'wind',
                  'temp', 'pressure_delta', 'humidity_delta']

NOW = datetime(2026, 8, 14, 15, 30)

# Same shape as the dashboard's ``wx`` dict (src/weather/service.py).
LIVE_WX = {
    "lat": 30.3165, "lon": 78.0322, "precip": 12.4, "humidity": 91.0, "pressure": 1003.2,
    "wind": 4.17, "temp": 19.8, "pressure_delta": -3.4, "humidity_delta": 7.5,
}

# The demo scenarios defined in app.py (history oldest first).
SCENARIOS = [
    ([10, 25, 60, 180], 98, 10, 995, 10, -9.2, 22.5),
    ([5, 20, 45, 150], 95, 12, 998, 8, -7.5, 18.0),
    ([15, 30, 55, 80], 88, 18, 1005, 6, -2.0, 5.0),
    ([2, 3, 4, 5], 60, 25, 1013, 2, 0.5, -2.0),
    ([8, 18, 35, 70], 92, 22, 1001, 12, -4.0, 12.0),
]


def _valid_frame():
    return tabular_features_from_weather(LIVE_WX, NOW, precip_mm=12.4, rain_lags_mm=(3.0, 1.5, 0.0))


def _load(name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load(MODEL_DIR / name)


def _legacy_main_frame(wx, now, history):
    """The main-path input exactly as app.py built it before the contract."""
    base = history[-1] if len(history) >= 1 else 0
    lag1 = history[-2] if len(history) >= 2 else 0
    lag2 = history[-3] if len(history) >= 3 else 0
    lag3 = history[-4] if len(history) >= 4 else 0
    frame = pd.DataFrame([[wx["lat"], wx["lon"], base, now.year, now.month, now.day, now.hour,
                           lag1, lag2, lag3, wx["humidity"], wx["pressure"], wx["wind"], wx["temp"],
                           wx["pressure_delta"], wx["humidity_delta"]]], columns=LEGACY_COLUMNS)
    return frame, np.array([[lag3, lag2, lag1, base]])


def _scenario_wx(row):
    history, humidity, temp, pressure, wind, p_delta, h_delta = row
    wx = {"lat": 30.7, "lon": 79.1, "precip": history[-1], "humidity": humidity, "temp": temp,
          "pressure": pressure, "wind": wind, "pressure_delta": p_delta, "humidity_delta": h_delta}
    return wx, history


# ---------------------------------------------------------------------------
# One documented source of truth
# ---------------------------------------------------------------------------

def test_tabular_schema_matches_the_previous_hard_coded_columns():
    assert TABULAR_V1.names == LEGACY_COLUMNS
    assert len(set(TABULAR_V1.names)) == 16
    assert TABULAR_V1.version == 1


def test_basic_schema_is_the_first_seven_tabular_features():
    assert BASIC_V1.names == LEGACY_COLUMNS[:7]


def test_sequence_schema_is_oldest_first_and_univariate():
    assert RAINFALL_SEQUENCE_V1.steps == ("rain_lag3", "rain_lag2", "rain_lag1", "precip_hour")
    assert RAINFALL_SEQUENCE_V1.input_shape == (4, 1)


def test_every_feature_documents_a_unit_and_label():
    for spec in TABULAR_V1.features:
        assert spec.unit and spec.label and spec.description
    assert TABULAR_V1.labels[2] == "Precip (1hr)"
    assert set(SCHEMAS) == {"cloudburst-tabular", "cloudburst-basic", "rainfall-sequence"}


def test_feature_contract_document_lists_every_feature():
    doc = (ROOT / "docs" / "feature-contract.md").read_text(encoding="utf-8")
    for spec in TABULAR_V1.features:
        assert f"`{spec.name}`" in doc
    for schema in SCHEMAS.values():
        assert schema.family in doc


@pytest.mark.parametrize("script, schema_name", [
    ("src/training/train_rf.py", "TABULAR_V1"),
    ("src/training/train_lstm.py", "RAINFALL_SEQUENCE_V1"),
    ("src/training/cloudburst_train_balanced.py", "BASIC_V1"),
])
def test_training_scripts_select_columns_from_the_contract(script, schema_name):
    source = (ROOT / script).read_text(encoding="utf-8")
    assert f"from src.prediction.feature_contract import {schema_name}" in source
    assert _literal_feature_lists(source) == []


def _literal_feature_lists(source):
    """List/tuple literals of 3+ strings that are contract feature names."""
    known = set(TABULAR_V1.names)
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) >= 3:
            values = [e.value for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
            if len(values) >= 3 and sum(v in known for v in values) >= 3:
                found.append(values)
    return found


def test_app_has_no_hand_written_feature_lists_or_frames():
    source = APP.read_text(encoding="utf-8")
    assert _literal_feature_lists(source) == []
    assert "reshape(1, 4, 1)" not in source
    for builder in ("tabular_features_from_weather(", "tabular_features(", "rainfall_sequence(",
                    "lstm_input(", "screen_loaded_models("):
        assert builder in source


# ---------------------------------------------------------------------------
# Saved artifacts agree with the contract
# ---------------------------------------------------------------------------

def test_random_forest_artifact_matches_tabular_contract():
    check = TABULAR_V1.check_model(_load("rf_cloudburst_model.pkl"), "Random Forest")
    assert check.status == "ok", check.detail


def test_xgboost_artifact_matches_tabular_contract():
    pytest.importorskip("xgboost")
    check = TABULAR_V1.check_model(_load("xgb_cloudburst_model.pkl"), "XGBoost")
    assert check.status == "ok", check.detail


def test_stacking_artifact_matches_tabular_contract():
    try:
        model = _load("stacking_cloudburst_model.pkl")
    except Exception as error:  # pickled with an older scikit-learn
        pytest.skip(f"stacking artifact cannot be loaded here: {type(error).__name__}: {error}")
    check = TABULAR_V1.check_model(model, "Stacking")
    assert check.status == "ok", check.detail


def test_legacy_basic_artifact_matches_basic_contract():
    check = BASIC_V1.check_model(_load("cloudburst_model.pkl"), "Basic RF")
    assert check.status == "ok", check.detail
    assert TABULAR_V1.check_model(_load("cloudburst_model.pkl"), "Basic RF").status == "mismatch"


def test_lstm_scaler_artifact_matches_sequence_contract():
    check = RAINFALL_SEQUENCE_V1.check_scaler(_load("lstm_scaler.pkl"))
    assert check.status == "ok", check.detail


def test_lstm_artifact_input_shape_matches_sequence_contract():
    """Reads the saved Keras config directly, so TensorFlow is not needed."""
    with zipfile.ZipFile(MODEL_DIR / "cloudburst_lstm_model.keras") as archive:
        config = json.loads(archive.read("config.json"))
    first = config["config"]["layers"][0]["config"]
    shape = first.get("batch_shape") or first.get("batch_input_shape")
    model = SimpleNamespace(input_shape=tuple(shape))
    check = RAINFALL_SEQUENCE_V1.check_model(model)
    assert check.status == "ok", check.detail


# ---------------------------------------------------------------------------
# Validation detects missing, extra, reordered and incorrectly typed features
# ---------------------------------------------------------------------------

def test_valid_frame_passes():
    frame = _valid_frame()
    assert list(frame.columns) == TABULAR_V1.names
    assert TABULAR_V1.validate_frame(frame) is frame


def test_missing_feature_is_rejected():
    with pytest.raises(FeatureContractError, match="missing columns: humidity_delta"):
        TABULAR_V1.validate_frame(_valid_frame().drop(columns=["humidity_delta"]))


def test_extra_feature_is_rejected():
    frame = _valid_frame().assign(elevation=1200.0)
    with pytest.raises(FeatureContractError, match="unexpected columns: elevation"):
        TABULAR_V1.validate_frame(frame)


def test_reordered_features_are_rejected():
    frame = _valid_frame()
    swapped = frame[["Longitude", "Latitude"] + TABULAR_V1.names[2:]]
    with pytest.raises(FeatureContractError, match="out of order"):
        TABULAR_V1.validate_frame(swapped)


def test_duplicate_feature_is_rejected():
    frame = _valid_frame()
    duplicated = pd.concat([frame, frame[["wind"]]], axis=1)
    with pytest.raises(FeatureContractError, match="duplicate columns: wind"):
        TABULAR_V1.validate_frame(duplicated)


@pytest.mark.parametrize("column, value, message", [
    ("humidity", "91%", "humidity must be numeric"),
    ("wind", None, "wind has missing or non-finite values"),
    ("pressure", np.nan, "pressure has missing or non-finite values"),
    ("temp", np.inf, "temp has missing or non-finite values"),
    ("hour", True, "hour must be numeric"),
])
def test_incorrectly_typed_or_missing_values_are_rejected(column, value, message):
    frame = _valid_frame()
    frame[column] = pd.Series([value], dtype=object if isinstance(value, str) or value is None else None)
    with pytest.raises(FeatureContractError, match=message):
        TABULAR_V1.validate_frame(frame)


@pytest.mark.parametrize("column, value, message", [
    ("humidity", 120.0, "humidity must be between 0 and 100 %"),
    ("precip_hour", -1.0, "precip_hour must be at least 0 mm/h"),
    ("Latitude", 95.0, "Latitude must be between -90 and 90 degrees"),
    ("hour", 24, "hour must be between 0 and 23"),
    ("month", 0, "month must be between 1 and 12"),
    ("pressure", 101.3, "pressure must be between 300 and 1100 hPa"),
])
def test_out_of_range_units_are_rejected(column, value, message):
    frame = _valid_frame()
    frame[column] = value
    with pytest.raises(FeatureContractError, match=message):
        TABULAR_V1.validate_frame(frame)


def test_fractional_calendar_value_is_rejected():
    frame = _valid_frame()
    frame["hour"] = 14.5
    with pytest.raises(FeatureContractError, match="hour must be a whole number"):
        TABULAR_V1.validate_frame(frame)


def test_all_problems_are_reported_together():
    frame = _valid_frame()
    frame["humidity"] = 150.0
    frame["wind"] = -2.0
    with pytest.raises(FeatureContractError) as error:
        TABULAR_V1.validate_frame(frame)
    assert len(error.value.problems) == 2
    assert error.value.contract == "cloudburst-tabular v1"


def test_non_dataframe_and_empty_input_are_rejected():
    with pytest.raises(FeatureContractError, match="expected a pandas DataFrame"):
        TABULAR_V1.validate_frame(_valid_frame().to_numpy())
    with pytest.raises(FeatureContractError, match="no rows"):
        TABULAR_V1.validate_frame(_valid_frame().iloc[0:0])


def test_builder_rejects_missing_or_extra_keys():
    values = _valid_frame().iloc[0].to_dict()
    del values["temp"]
    with pytest.raises(FeatureContractError, match="missing columns: temp"):
        TABULAR_V1.build_frame(values)
    with pytest.raises(FeatureContractError, match="expected 3 rainfall lags"):
        tabular_features_from_weather(LIVE_WX, NOW, precip_mm=1.0, rain_lags_mm=(1.0, 2.0))


# ---------------------------------------------------------------------------
# LSTM sequence contract
# ---------------------------------------------------------------------------

def test_rainfall_sequence_is_oldest_first():
    seq = rainfall_sequence(40.0, 30.0, 20.0, 10.0)
    assert seq.tolist() == [[10.0, 20.0, 30.0, 40.0]]


@pytest.mark.parametrize("sequence, message", [
    (np.array([[1.0, 2.0, 3.0]]), r"expected shape \(samples, 4\)"),
    (np.array([1.0, 2.0, 3.0, 4.0]), r"expected shape \(samples, 4\)"),
    (np.array([[1.0, -2.0, 3.0, 4.0]]), "rain_lag2 must be at least 0 mm/h"),
    (np.array([[1.0, np.nan, 3.0, 4.0]]), "rain_lag2 has missing or non-finite values"),
    (np.array([["1", "2", "3", "4"]]), "rain_lag3 must be numeric"),
])
def test_invalid_sequences_are_rejected(sequence, message):
    with pytest.raises(FeatureContractError, match=message):
        RAINFALL_SEQUENCE_V1.validate_sequence(sequence)


def test_lstm_input_matches_previous_manual_scaling():
    scaler = _load("lstm_scaler.pkl")
    for row in SCENARIOS:
        wx, history = _scenario_wx(row)
        base, lag1, lag2, lag3 = split_rainfall_history(history)
        old = scaler.transform(np.array([[lag3, lag2, lag1, base]])).reshape(1, 4, 1)
        new = lstm_input(scaler, rainfall_sequence(base, lag1, lag2, lag3))
        assert new.shape == (1, 4, 1)
        np.testing.assert_array_equal(new, old)


def test_scaler_with_wrong_width_is_rejected():
    scaler = SimpleNamespace(n_features_in_=3, transform=lambda a: a)
    with pytest.raises(FeatureContractError, match="fitted on 3 columns"):
        lstm_input(scaler, rainfall_sequence(1.0, 0.0, 0.0, 0.0))


def test_scaler_returning_wrong_shape_is_rejected():
    scaler = SimpleNamespace(n_features_in_=4, transform=lambda a: a[:, :3])
    with pytest.raises(FeatureContractError, match="scaler returned shape"):
        lstm_input(scaler, rainfall_sequence(1.0, 0.0, 0.0, 0.0))


# ---------------------------------------------------------------------------
# Equivalence with the previous inference code
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("row", SCENARIOS)
def test_main_path_frame_is_identical_to_previous_construction(row):
    wx, history = _scenario_wx(row)
    for hist in (history, history[-1:], history[-2:]):
        old_frame, old_seq = _legacy_main_frame(wx, NOW, hist)
        base, lag1, lag2, lag3 = split_rainfall_history(hist)
        new_frame = tabular_features_from_weather(wx, NOW, precip_mm=base, rain_lags_mm=(lag1, lag2, lag3))
        pd.testing.assert_frame_equal(new_frame, old_frame)  # names, order, values and dtypes
        np.testing.assert_array_equal(rainfall_sequence(base, lag1, lag2, lag3), old_seq)


def test_random_forest_predictions_are_unchanged():
    rf = _load("rf_cloudburst_model.pkl")
    for row in SCENARIOS:
        wx, history = _scenario_wx(row)
        old_frame, _ = _legacy_main_frame(wx, NOW, history)
        base, lag1, lag2, lag3 = split_rainfall_history(history)
        new_frame = tabular_features_from_weather(wx, NOW, precip_mm=base, rain_lags_mm=(lag1, lag2, lag3))
        np.testing.assert_array_equal(rf.predict_proba(new_frame), rf.predict_proba(old_frame))


def test_split_rainfall_history_pads_with_zero():
    assert split_rainfall_history([]) == (0, 0, 0, 0)
    assert split_rainfall_history([7]) == (7, 0, 0, 0)
    assert split_rainfall_history([1, 2, 3, 4, 5]) == (5, 4, 3, 2)


# ---------------------------------------------------------------------------
# Parity between the main and watchlist paths
# ---------------------------------------------------------------------------

def _watchlist_frame(wx, lat, lon, now):
    """What predict_for_watchlist builds: no stored history, explicit lat/lon."""
    return tabular_features_from_weather(wx, now, precip_mm=wx["precip"], rain_lags_mm=(0.0, 0.0, 0.0),
                                         latitude=lat, longitude=lon)


def test_main_and_watchlist_paths_supply_compatible_features():
    rf = _load("rf_cloudburst_model.pkl")
    main = tabular_features_from_weather(LIVE_WX, NOW, precip_mm=LIVE_WX["precip"], rain_lags_mm=(0, 0, 0))
    watch = _watchlist_frame(LIVE_WX, LIVE_WX["lat"], LIVE_WX["lon"], NOW)

    assert list(main.columns) == list(watch.columns) == TABULAR_V1.names
    np.testing.assert_allclose(main.to_numpy(dtype=float), watch.to_numpy(dtype=float))
    np.testing.assert_array_equal(rf.predict_proba(main), rf.predict_proba(watch))
    np.testing.assert_array_equal(
        rainfall_sequence(LIVE_WX["precip"], 0, 0, 0), rainfall_sequence(LIVE_WX["precip"], 0.0, 0.0, 0.0)
    )


def test_watchlist_uses_its_own_coordinates():
    watch = _watchlist_frame(LIVE_WX, 29.95, 78.16, NOW)
    assert watch.loc[0, "Latitude"] == 29.95
    assert watch.loc[0, "Longitude"] == 78.16


def test_app_watchlist_prediction_feeds_contract_frames(monkeypatch):
    """Drive the real predict_for_watchlist with recording fake models."""
    core = pytest.importorskip("test_app_core")  # imports app.py with UI stubs
    app = core.app
    seen = {}

    class Recorder:
        feature_names_in_ = np.array(TABULAR_V1.names, dtype=object)

        def __init__(self, key):
            self.key = key

        def predict_proba(self, frame):
            seen[self.key] = frame
            return np.array([[0.7, 0.3]])

    class FakeScaler:
        n_features_in_ = 4

        def transform(self, array):
            seen["seq"] = array
            return np.asarray(array, dtype=float) / 100.0

    class FakeLSTM:
        input_shape = (None, 4, 1)

        def predict(self, x, verbose=0):
            seen["lstm"] = x
            return np.array([[0.5]])

    monkeypatch.setattr(app, "get_weather", lambda query: dict(LIVE_WX))
    monkeypatch.setattr(app, "rf_model", Recorder("rf"))
    monkeypatch.setattr(app, "xgb_model", Recorder("xgb"))
    monkeypatch.setattr(app, "stacking_model", Recorder("stack"))
    monkeypatch.setattr(app, "lstm_model", FakeLSTM())
    monkeypatch.setattr(app, "lstm_scaler", FakeScaler())

    result = app.predict_for_watchlist("Kedarnath", 30.73, 79.07, NOW)

    assert result is not None
    expected = _watchlist_frame(LIVE_WX, 30.73, 79.07, NOW)
    for key in ("rf", "xgb", "stack"):
        pd.testing.assert_frame_equal(seen[key], expected)
    assert seen["seq"].tolist() == [[0.0, 0.0, 0.0, LIVE_WX["precip"]]]
    assert seen["lstm"].shape == (1, 4, 1)


def test_app_watchlist_skips_location_with_invalid_inputs(monkeypatch):
    core = pytest.importorskip("test_app_core")
    app = core.app
    bad = dict(LIVE_WX, humidity=140.0)
    monkeypatch.setattr(app, "get_weather", lambda query: bad)
    rf = SimpleNamespace(predict_proba=lambda frame: pytest.fail("model must not be called"))
    monkeypatch.setattr(app, "rf_model", rf)
    assert app.predict_for_watchlist("Bad", 30.0, 79.0, NOW) is None


# ---------------------------------------------------------------------------
# Lead-time forecast rows
# ---------------------------------------------------------------------------

def test_forecast_hours_past_midnight_stay_valid():
    late = datetime(2026, 8, 14, 22, 0)
    rows = [
        tabular_features(latitude=30.3, longitude=78.0, precip_mm=5.0, when=late + timedelta(hours=i + 1),
                         rain_lags_mm=(1.0, 0.0, 0.0), humidity_pct=90.0, pressure_hpa=1001.0,
                         wind_ms=3.0, temp_c=18.0, pressure_delta_hpa=-2.0, humidity_delta_pct=5.0)
        for i in range(12)
    ]
    hours = [int(r.loc[0, "hour"]) for r in rows]
    assert hours[:3] == [23, 0, 1]
    assert rows[1].loc[0, "day"] == 15
    # The previous now.hour + i + 1 arithmetic produced hour values up to 34.
    with pytest.raises(FeatureContractError, match="hour must be between 0 and 23"):
        TABULAR_V1.validate_frame(rows[0].assign(hour=late.hour + 3))


# ---------------------------------------------------------------------------
# Load-time compatibility checks
# ---------------------------------------------------------------------------

def _tabular_model(names):
    return SimpleNamespace(feature_names_in_=np.array(names, dtype=object))


GOOD_RF = _tabular_model(TABULAR_V1.names)
GOOD_LSTM = SimpleNamespace(input_shape=(None, 4, 1))
GOOD_SCALER = SimpleNamespace(n_features_in_=4)


def test_compatible_models_are_kept():
    screened = screen_loaded_models(GOOD_RF, GOOD_RF, GOOD_RF, GOOD_LSTM, GOOD_SCALER)
    assert screened.issues == []
    assert screened.xgb_model is GOOD_RF and screened.lstm_model is GOOD_LSTM
    assert {c.status for c in screened.checks} == {"ok"}


def test_mismatched_required_random_forest_raises_clear_error():
    reordered = _tabular_model(TABULAR_V1.names[::-1])
    with pytest.raises(FeatureContractError, match="Random Forest model was trained on different features"):
        screen_loaded_models(reordered, None, None, None, None)


def test_mismatched_optional_models_are_disabled_and_reported():
    old_xgb = _tabular_model(BASIC_V1.names)
    screened = screen_loaded_models(GOOD_RF, old_xgb, GOOD_RF, SimpleNamespace(input_shape=(None, 6, 1)), GOOD_SCALER)
    assert screened.xgb_model is None
    assert screened.stacking_model is GOOD_RF
    assert screened.lstm_model is None and screened.lstm_scaler is None
    assert len(screened.issues) == 2
    assert "XGBoost model was trained on different features" in screened.issues[0]
    assert "missing columns: rain_lag1" in screened.issues[0]
    assert "LSTM model expects input shape (6, 1)" in screened.issues[1]


def test_scaler_mismatch_disables_lstm():
    screened = screen_loaded_models(GOOD_RF, None, None, GOOD_LSTM, SimpleNamespace(n_features_in_=16))
    assert screened.lstm_model is None and screened.lstm_scaler is None
    assert "LSTM scaler was fitted on 16 columns" in screened.issues[0]


def test_feature_count_only_models():
    wrong = SimpleNamespace(n_features_in_=7)
    assert TABULAR_V1.check_model(wrong, "m").status == "mismatch"
    right = SimpleNamespace(n_features_in_=16)
    assert TABULAR_V1.check_model(right, "m").status == "unverified"


def test_models_without_metadata_are_kept_as_unverified():
    bare = object()
    screened = screen_loaded_models(bare, bare, None, object(), object())
    assert screened.issues == []
    assert screened.xgb_model is bare
    assert {c.status for c in screened.checks} == {"unverified"}
