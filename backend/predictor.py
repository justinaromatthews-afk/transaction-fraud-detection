"""Load the saved model and score one transaction."""
import math
import os
from pathlib import Path

import joblib
import pandas as pd

from .features import NUMERIC_INPUTS, TRANSACTION_TYPES, add_features

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "fraud_detection_xgboost.pkl"
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(DEFAULT_MODEL_PATH))).expanduser()


def validate(data) -> dict:
    """Check the request body and return clean values. Raises ValueError."""
    if not isinstance(data, dict):
        raise ValueError("Send a JSON object with the transaction fields.")

    kind = data.get("type")
    if kind not in TRANSACTION_TYPES:
        raise ValueError(f"'type' must be one of: {', '.join(TRANSACTION_TYPES)}.")

    clean = {"type": kind}
    for name in NUMERIC_INPUTS:
        value = data.get(name)
        if isinstance(value, bool):
            raise ValueError(f"'{name}' must be a number.")
        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"'{name}' is required and must be a number.") from None
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"'{name}' must be zero or a positive number.")
        clean[name] = value

    if not clean["step"].is_integer() or clean["step"] < 1:
        raise ValueError("'step' must be a whole number, 1 or higher.")
    clean["step"] = int(clean["step"])
    return clean


class Predictor:
    def __init__(self, path: Path = MODEL_PATH):
        artifact = joblib.load(path)
        self.preprocessor = artifact["preprocessor"]
        self.model = artifact["model"]
        self.threshold = float(artifact["threshold"])
        self.features = artifact["features"]

    def predict(self, transaction: dict) -> dict:
        row = add_features(pd.DataFrame([transaction]))[self.features]
        probability = float(self.model.predict_proba(self.preprocessor.transform(row))[0, 1])
        return {
            "fraud_probability": probability,
            "threshold": self.threshold,
            "is_fraud": probability >= self.threshold,
        }
