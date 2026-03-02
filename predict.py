import logging
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from config import DATA_PATH, MODEL_PATH, PREPROCESSOR_PATH, ensure_directories


logger = logging.getLogger("predict")


def load_artifacts() -> Tuple[Pipeline | None, Dict[str, Any]]:
    ensure_directories()
    metadata: Dict[str, Any] = {}

    try:
        model: Pipeline = joblib.load(MODEL_PATH)
        metadata["model_path"] = MODEL_PATH
    except Exception as exc:
        logger.warning("Could not load model from %s: %s", MODEL_PATH, exc)
        return None, metadata

    try:
        preprocessor = joblib.load(PREPROCESSOR_PATH)
        metadata["preprocessor_loaded"] = True
    except Exception:
        metadata["preprocessor_loaded"] = False

    return model, metadata


def predict_from_row(model: Pipeline, row: Dict[str, Any]) -> Tuple[Any, float]:
    df = pd.DataFrame([row])
    try:
        proba = model.predict_proba(df)[0]
        pred = model.classes_[int(np.argmax(proba))]
        confidence = float(np.max(proba))
    except Exception:
        pred = model.predict(df)[0]
        confidence = 0.0
    return pred, confidence


def get_dataset_summary() -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    try:
        df = pd.read_csv(DATA_PATH)
    except Exception as exc:
        logger.warning("Unable to read dataset for summary: %s", exc)
        return summary

    summary["rows"], summary["cols"] = df.shape
    if df.shape[1] > 0:
        target_col = df.columns[-1]
        if not pd.api.types.is_numeric_dtype(df[target_col]):
            summary["class_distribution"] = (
                df[target_col].value_counts().to_dict()
            )
    return summary

