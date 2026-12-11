import json

import joblib
import numpy as np
import pandas as pd

from src.predict import PROJECT_ROOT


PROCESSED_DIR = PROJECT_ROOT / "data/processed"

SCALER_PATH = (
    PROCESSED_DIR / "fd001_minmax_scaler.joblib"
)

METADATA_PATH = (
    PROCESSED_DIR / "fd001_window30_metadata.json"
)

RAW_COLUMNS = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)


class RULPreprocessor:
    """Prepare raw aircraft engine data for RUL prediction."""

    def __init__(self):

        with open(METADATA_PATH, encoding="utf-8") as file:
            metadata = json.load(file)

        self.feature_columns = metadata["feature_columns"]
        self.window_length = metadata["window_length"]

        self.scaler = joblib.load(SCALER_PATH)

        if list(self.scaler.feature_names_in_) != self.feature_columns:
            raise ValueError("Scaler feature configuration mismatch")

    def transform(self, data: pd.DataFrame) -> np.ndarray:
        """Transform one engine history into a model input window."""

        missing = [
            column for column in RAW_COLUMNS
            if column not in data.columns
        ]

        if missing:
            raise ValueError(f"Missing columns: {missing}")

        data = data[RAW_COLUMNS].apply(
            pd.to_numeric, errors="raise"
        )

        if len(data) < self.window_length:
            raise ValueError(
                f"At least {self.window_length} cycles required"
            )

        if not np.isfinite(data.to_numpy()).all():
            raise ValueError("Input contains NaN or infinity")

        if data["engine_id"].nunique() != 1:
            raise ValueError("Only one engine per request is allowed")

        data = data.sort_values("cycle")

        cycles = data["cycle"].to_numpy()

        if np.any(cycles < 1) or np.any(cycles % 1 != 0):
            raise ValueError("Cycles must be positive integers")

        if not np.all(np.diff(cycles) == 1):
            raise ValueError(
                "Cycles must be consecutive and unique"
            )

        features = data[self.feature_columns]

        scaled = self.scaler.transform(features)

        window = scaled[-self.window_length:]

        window = np.asarray(window, dtype=np.float32)

        if not np.isfinite(window).all():
            raise ValueError("Invalid scaled sensor values")

        return window
