"""Versioned feature contracts shared by training and inference.

This module is the single source of truth for the inputs each model family
expects: feature names, order, units, valid ranges and missing-value handling.
Training scripts select their columns from these schemas, and the dashboard
builds every model input through the builders below, so the main prediction,
the watchlist and the forecast lead-time scan cannot drift apart.

Model families
--------------
``TABULAR_V1``  16 features. Random Forest, XGBoost and the stacking model
                (``src/training/train_rf.py``).
``BASIC_V1``    The first 7 tabular features. The legacy balanced Random
                Forest (``src/training/cloudburst_train_balanced.py``); not
                used by the dashboard.
``RAINFALL_SEQUENCE_V1``
                4 hourly rainfall steps, oldest first, shaped ``(n, 4, 1)``
                after MinMax scaling. The attention LSTM
                (``src/training/train_lstm.py``).

Changing any schema (adding, removing, reordering or re-defining a feature)
is a breaking change: bump ``version``, retrain the affected models and
update docs/feature-contract.md.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


class FeatureContractError(ValueError):
    """Model input or a saved model does not match a feature contract."""

    def __init__(self, contract: str, problems: Sequence[str]):
        self.contract = contract
        self.problems = list(problems)
        super().__init__(f"{contract} feature contract violated: " + "; ".join(self.problems))


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    label: str
    unit: str
    description: str
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    integer: bool = False

    def range_text(self) -> str:
        unit = f" {self.unit}" if self.unit and self.unit != "-" else ""
        if self.minimum is not None and self.maximum is not None:
            return f"between {_num(self.minimum)} and {_num(self.maximum)}{unit}"
        if self.minimum is not None:
            return f"at least {_num(self.minimum)}{unit}"
        if self.maximum is not None:
            return f"at most {_num(self.maximum)}{unit}"
        return "finite"


def _num(value: float) -> str:
    return f"{value:g}"


@dataclass(frozen=True)
class ContractCheck:
    """Result of comparing a loaded model artifact with a contract."""

    model: str
    status: str  # "ok", "unverified" or "mismatch"
    detail: str

    @property
    def ok(self) -> bool:
        return self.status != "mismatch"


def _string_list(values: Any) -> Optional[List[str]]:
    """Feature names recorded on a fitted model, or None if unusable."""
    if values is None:
        return None
    try:
        items = list(values)
    except TypeError:
        return None
    if not items or not all(isinstance(item, str) for item in items):
        return None
    return [str(item) for item in items]


def _exact_int(value: Any) -> Optional[int]:
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        return int(value)
    return None


def _describe_column_mismatch(expected: Sequence[str], actual: Sequence[str]) -> List[str]:
    problems = []
    duplicates = sorted({name for name in actual if list(actual).count(name) > 1})
    if duplicates:
        problems.append(f"duplicate columns: {', '.join(duplicates)}")
    missing = [name for name in expected if name not in actual]
    extra = [name for name in actual if name not in expected]
    if missing:
        problems.append(f"missing columns: {', '.join(missing)}")
    if extra:
        problems.append(f"unexpected columns: {', '.join(dict.fromkeys(extra))}")
    if not problems and list(actual) != list(expected):
        problems.append(
            "columns are out of order: expected [" + ", ".join(expected)
            + "] but got [" + ", ".join(actual) + "]"
        )
    return problems


def _check_values(spec: FeatureSpec, values: np.ndarray) -> List[str]:
    """Missing-value, type and range checks for one feature's values."""
    missing_message = f"{spec.name} has missing or non-finite values (models were trained without missing values)"
    if values.dtype.kind == "O" and pd.isna(values).any():
        return [missing_message]
    if values.dtype.kind not in "iuf":
        return [f"{spec.name} must be numeric ({spec.unit}), got dtype {values.dtype}"]
    as_float = values.astype(float)
    if not np.isfinite(as_float).all():
        return [missing_message]
    problems = []
    if spec.integer and not np.equal(np.floor(as_float), as_float).all():
        problems.append(f"{spec.name} must be a whole number")
    low = spec.minimum is not None and (as_float < spec.minimum).any()
    high = spec.maximum is not None and (as_float > spec.maximum).any()
    if low or high:
        bad = as_float[(as_float < spec.minimum) if low else (as_float > spec.maximum)][0]
        problems.append(f"{spec.name} must be {spec.range_text()}, got {_num(bad)}")
    return problems


@dataclass(frozen=True)
class TabularSchema:
    """Named, ordered columns for scikit-learn style estimators."""

    family: str
    version: int
    features: Tuple[FeatureSpec, ...]
    training_script: str
    artifacts: Tuple[str, ...]

    @property
    def contract_id(self) -> str:
        return f"{self.family} v{self.version}"

    @property
    def names(self) -> List[str]:
        return [spec.name for spec in self.features]

    @property
    def labels(self) -> List[str]:
        return [spec.label for spec in self.features]

    def validate_frame(self, frame: Any) -> pd.DataFrame:
        """Raises FeatureContractError unless ``frame`` is a valid model input."""
        if not isinstance(frame, pd.DataFrame):
            raise FeatureContractError(self.contract_id, [f"expected a pandas DataFrame, got {type(frame).__name__}"])
        problems = _describe_column_mismatch(self.names, [str(c) for c in frame.columns])
        if problems:
            raise FeatureContractError(self.contract_id, problems)
        if frame.empty:
            raise FeatureContractError(self.contract_id, ["input has no rows"])
        for spec in self.features:
            column = frame[spec.name]
            if pd.api.types.is_bool_dtype(column):
                problems.append(f"{spec.name} must be numeric ({spec.unit}), got dtype bool")
                continue
            problems.extend(_check_values(spec, column.to_numpy()))
        if problems:
            raise FeatureContractError(self.contract_id, problems)
        return frame

    def build_frame(self, values: Mapping[str, Any]) -> pd.DataFrame:
        """One validated input row from ``{feature name: value}``."""
        problems = _describe_column_mismatch(self.names, list(values))
        if problems:
            raise FeatureContractError(self.contract_id, problems)
        frame = pd.DataFrame([[values[name] for name in self.names]], columns=self.names)
        return self.validate_frame(frame)

    def check_model(self, model: Any, model_name: str) -> ContractCheck:
        """Compares the feature metadata a fitted model recorded with this schema."""
        recorded = _string_list(getattr(model, "feature_names_in_", None))
        if recorded is not None:
            problems = _describe_column_mismatch(self.names, recorded)
            if problems:
                return ContractCheck(model_name, "mismatch",
                                     f"{model_name} was trained on different features than {self.contract_id}: "
                                     + "; ".join(problems))
            return ContractCheck(model_name, "ok", f"{model_name} matches {self.contract_id}")
        count = _exact_int(getattr(model, "n_features_in_", None))
        if count is not None and count != len(self.features):
            return ContractCheck(model_name, "mismatch",
                                 f"{model_name} expects {count} features but {self.contract_id} "
                                 f"defines {len(self.features)}")
        if count is not None:
            return ContractCheck(model_name, "unverified",
                                 f"{model_name} does not record feature names; only the feature count "
                                 f"({count}) was checked against {self.contract_id}")
        return ContractCheck(model_name, "unverified",
                             f"{model_name} does not expose feature metadata; it could not be checked "
                             f"against {self.contract_id}")


@dataclass(frozen=True)
class SequenceSchema:
    """Fixed-length univariate sequence for the LSTM: ``(samples, steps, 1)``."""

    family: str
    version: int
    steps: Tuple[str, ...]  # oldest first
    unit: str
    minimum: float
    training_script: str
    artifacts: Tuple[str, ...]

    channels = 1

    @property
    def contract_id(self) -> str:
        return f"{self.family} v{self.version}"

    @property
    def timesteps(self) -> int:
        return len(self.steps)

    @property
    def input_shape(self) -> Tuple[int, int]:
        """Model input shape without the batch dimension."""
        return (self.timesteps, self.channels)

    def _spec(self, name: str) -> FeatureSpec:
        return FeatureSpec(name, name, self.unit, "hourly rainfall", minimum=self.minimum)

    def validate_sequence(self, sequence: Any) -> np.ndarray:
        """Raises unless ``sequence`` is a ``(samples, steps)`` array of valid rainfall."""
        array = np.asarray(sequence)
        if array.ndim != 2 or array.shape[1] != self.timesteps or array.shape[0] == 0:
            raise FeatureContractError(
                self.contract_id,
                [f"expected shape (samples, {self.timesteps}) ordered "
                 f"[{', '.join(self.steps)}], got {array.shape}"],
            )
        problems = []
        for index, name in enumerate(self.steps):
            problems.extend(_check_values(self._spec(name), array[:, index]))
        if problems:
            raise FeatureContractError(self.contract_id, problems)
        return array

    def build_sequence(self, values: Mapping[str, Any]) -> np.ndarray:
        """One validated sequence row from ``{step name: rainfall}``, oldest first."""
        problems = _describe_column_mismatch(self.steps, list(values))
        if problems:
            raise FeatureContractError(self.contract_id, problems)
        return self.validate_sequence(np.array([[values[name] for name in self.steps]]))

    def check_scaler(self, scaler: Any, name: str = "LSTM scaler") -> ContractCheck:
        count = _exact_int(getattr(scaler, "n_features_in_", None))
        if count is None:
            return ContractCheck(name, "unverified",
                                 f"{name} does not expose n_features_in_; it could not be checked "
                                 f"against {self.contract_id}")
        if count != self.timesteps:
            return ContractCheck(name, "mismatch",
                                 f"{name} was fitted on {count} columns but {self.contract_id} "
                                 f"has {self.timesteps} steps")
        return ContractCheck(name, "ok", f"{name} matches {self.contract_id}")

    def check_model(self, model: Any, name: str = "LSTM") -> ContractCheck:
        shape = getattr(model, "input_shape", None)
        if not isinstance(shape, (tuple, list)) or len(shape) < 2:
            return ContractCheck(name, "unverified",
                                 f"{name} does not expose an input shape; it could not be checked "
                                 f"against {self.contract_id}")
        actual = tuple(shape[1:])
        if actual != self.input_shape:
            return ContractCheck(name, "mismatch",
                                 f"{name} expects input shape {actual} but {self.contract_id} "
                                 f"produces {self.input_shape}")
        return ContractCheck(name, "ok", f"{name} matches {self.contract_id}")

    def scale(self, scaler: Any, sequence: Any) -> np.ndarray:
        """Validates, scales with the saved MinMax scaler and reshapes to ``(n, steps, 1)``."""
        array = self.validate_sequence(sequence)
        check = self.check_scaler(scaler)
        if check.status == "mismatch":
            raise FeatureContractError(self.contract_id, [check.detail])
        scaled = np.asarray(scaler.transform(array))
        if scaled.shape != array.shape:
            raise FeatureContractError(
                self.contract_id, [f"scaler returned shape {scaled.shape}, expected {array.shape}"]
            )
        return scaled.reshape(array.shape[0], self.timesteps, self.channels)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

_RAIN = "mm/h"

TABULAR_FEATURES: Tuple[FeatureSpec, ...] = (
    FeatureSpec("Latitude", "Latitude", "degrees", "Location latitude (WGS84)", -90, 90),
    FeatureSpec("Longitude", "Longitude", "degrees", "Location longitude (WGS84)", -180, 180),
    FeatureSpec("precip_hour", "Precip (1hr)", _RAIN, "Rainfall in the current hour", 0),
    FeatureSpec("year", "Year", "-", "Calendar year of the prediction hour", 1900, 2200, integer=True),
    FeatureSpec("month", "Month", "-", "Month of the prediction hour", 1, 12, integer=True),
    FeatureSpec("day", "Day", "-", "Day of month of the prediction hour", 1, 31, integer=True),
    FeatureSpec("hour", "Hour", "-", "Hour of day of the prediction hour (0-23)", 0, 23, integer=True),
    FeatureSpec("rain_lag1", "Lag 1hr", _RAIN, "Rainfall one hour earlier", 0),
    FeatureSpec("rain_lag2", "Lag 2hr", _RAIN, "Rainfall two hours earlier", 0),
    FeatureSpec("rain_lag3", "Lag 3hr", _RAIN, "Rainfall three hours earlier", 0),
    FeatureSpec("humidity", "Humidity", "%", "Relative humidity", 0, 100),
    FeatureSpec("pressure", "Pressure", "hPa", "Surface pressure", 300, 1100),
    FeatureSpec("wind", "Wind", "m/s", "Wind speed", 0),
    FeatureSpec("temp", "Temp", "°C", "Air temperature", -90, 60),
    FeatureSpec("pressure_delta", "Pressure Drop", "hPa/3h", "Pressure now minus 3 hours ago"),
    FeatureSpec("humidity_delta", "Humidity Spike", "%/3h", "Humidity now minus 3 hours ago", -100, 100),
)

TABULAR_V1 = TabularSchema(
    family="cloudburst-tabular",
    version=1,
    features=TABULAR_FEATURES,
    training_script="src/training/train_rf.py",
    artifacts=("rf_cloudburst_model.pkl", "xgb_cloudburst_model.pkl", "stacking_cloudburst_model.pkl"),
)

BASIC_V1 = TabularSchema(
    family="cloudburst-basic",
    version=1,
    features=TABULAR_FEATURES[:7],
    training_script="src/training/cloudburst_train_balanced.py",
    artifacts=("cloudburst_model.pkl",),
)

RAINFALL_SEQUENCE_V1 = SequenceSchema(
    family="rainfall-sequence",
    version=1,
    steps=("rain_lag3", "rain_lag2", "rain_lag1", "precip_hour"),
    unit=_RAIN,
    minimum=0,
    training_script="src/training/train_lstm.py",
    artifacts=("cloudburst_lstm_model.keras", "lstm_scaler.pkl"),
)


# ---------------------------------------------------------------------------
# Shared builders used by every inference path
# ---------------------------------------------------------------------------

def split_rainfall_history(history: Sequence[float]) -> Tuple[float, float, float, float]:
    """``(current, lag1, lag2, lag3)`` from hourly rainfall, oldest first.

    Missing earlier hours are filled with 0, matching how the dashboard has
    always treated a short history.
    """
    values = list(history)
    current = values[-1] if len(values) >= 1 else 0
    lag1 = values[-2] if len(values) >= 2 else 0
    lag2 = values[-3] if len(values) >= 3 else 0
    lag3 = values[-4] if len(values) >= 4 else 0
    return current, lag1, lag2, lag3


def tabular_features(
    *,
    latitude,
    longitude,
    precip_mm,
    when: datetime,
    rain_lags_mm: Sequence[float],
    humidity_pct,
    pressure_hpa,
    wind_ms,
    temp_c,
    pressure_delta_hpa,
    humidity_delta_pct,
) -> pd.DataFrame:
    """One validated TABULAR_V1 row. ``rain_lags_mm`` is ``(lag1, lag2, lag3)``."""
    if len(rain_lags_mm) != 3:
        raise FeatureContractError(TABULAR_V1.contract_id,
                                   [f"expected 3 rainfall lags (lag1, lag2, lag3), got {len(rain_lags_mm)}"])
    lag1, lag2, lag3 = rain_lags_mm
    return TABULAR_V1.build_frame({
        "Latitude": latitude,
        "Longitude": longitude,
        "precip_hour": precip_mm,
        "year": when.year,
        "month": when.month,
        "day": when.day,
        "hour": when.hour,
        "rain_lag1": lag1,
        "rain_lag2": lag2,
        "rain_lag3": lag3,
        "humidity": humidity_pct,
        "pressure": pressure_hpa,
        "wind": wind_ms,
        "temp": temp_c,
        "pressure_delta": pressure_delta_hpa,
        "humidity_delta": humidity_delta_pct,
    })


def tabular_features_from_weather(
    wx: Mapping[str, Any],
    when: datetime,
    *,
    precip_mm,
    rain_lags_mm: Sequence[float],
    latitude=None,
    longitude=None,
) -> pd.DataFrame:
    """TABULAR_V1 row from the dashboard ``wx`` dict (see src/weather/service.py).

    ``wx`` supplies humidity (%), pressure (hPa), wind (m/s), temperature (°C)
    and the 3-hour pressure/humidity changes. Latitude and longitude default
    to ``wx["lat"]``/``wx["lon"]``.
    """
    return tabular_features(
        latitude=wx["lat"] if latitude is None else latitude,
        longitude=wx["lon"] if longitude is None else longitude,
        precip_mm=precip_mm,
        when=when,
        rain_lags_mm=rain_lags_mm,
        humidity_pct=wx["humidity"],
        pressure_hpa=wx["pressure"],
        wind_ms=wx["wind"],
        temp_c=wx["temp"],
        pressure_delta_hpa=wx["pressure_delta"],
        humidity_delta_pct=wx["humidity_delta"],
    )


def rainfall_sequence(current, lag1, lag2, lag3) -> np.ndarray:
    """One validated RAINFALL_SEQUENCE_V1 row ``[[lag3, lag2, lag1, current]]``."""
    return RAINFALL_SEQUENCE_V1.build_sequence({
        "rain_lag3": lag3, "rain_lag2": lag2, "rain_lag1": lag1, "precip_hour": current,
    })


def lstm_input(scaler: Any, sequence: Any) -> np.ndarray:
    """Scaled LSTM input of shape ``(n, 4, 1)``."""
    return RAINFALL_SEQUENCE_V1.scale(scaler, sequence)


# ---------------------------------------------------------------------------
# Load-time compatibility checks
# ---------------------------------------------------------------------------

@dataclass
class ScreenedModels:
    """Loaded models after contract checks; incompatible optional models are None."""

    rf_model: Any
    xgb_model: Any
    stacking_model: Any
    lstm_model: Any
    lstm_scaler: Any
    checks: List[ContractCheck]

    @property
    def issues(self) -> List[str]:
        return [check.detail for check in self.checks if check.status == "mismatch"]


def screen_loaded_models(rf_model, xgb_model, stacking_model, lstm_model, lstm_scaler) -> ScreenedModels:
    """Checks every loaded artifact against its contract.

    The Random Forest is required, so a mismatch raises FeatureContractError.
    An incompatible optional model is disabled (set to None) and reported in
    ``issues``; the LSTM and its scaler are disabled together. Models that do
    not record enough metadata are kept and reported as ``unverified``.
    """
    checks: List[ContractCheck] = []

    rf_check = TABULAR_V1.check_model(rf_model, "Random Forest model")
    checks.append(rf_check)
    if not rf_check.ok:
        raise FeatureContractError(TABULAR_V1.contract_id, [rf_check.detail])

    def screen_tabular(model, name):
        if model is None:
            return None
        check = TABULAR_V1.check_model(model, name)
        checks.append(check)
        return model if check.ok else None

    xgb_model = screen_tabular(xgb_model, "XGBoost model")
    stacking_model = screen_tabular(stacking_model, "Stacking model")

    if lstm_model is not None and lstm_scaler is not None:
        model_check = RAINFALL_SEQUENCE_V1.check_model(lstm_model, "LSTM model")
        scaler_check = RAINFALL_SEQUENCE_V1.check_scaler(lstm_scaler, "LSTM scaler")
        checks.extend([model_check, scaler_check])
        if not (model_check.ok and scaler_check.ok):
            lstm_model, lstm_scaler = None, None

    return ScreenedModels(rf_model, xgb_model, stacking_model, lstm_model, lstm_scaler, checks)


SCHEMAS: Dict[str, Any] = {
    schema.family: schema for schema in (TABULAR_V1, BASIC_V1, RAINFALL_SEQUENCE_V1)
}
