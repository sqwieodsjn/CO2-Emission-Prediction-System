import logging
import os
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from config import DATA_PATH, MODEL_PATH, PREPROCESSOR_PATH, ensure_directories
from utils import build_preprocessing_pipeline, logger


RANDOM_STATE = 42


def load_dataset(path: str = DATA_PATH) -> pd.DataFrame:
    ensure_directories()
    if not os.path.exists(path):
        logger.warning("Dataset not found at %s", path)
        raise FileNotFoundError(
            f"Dataset not found at {path}. Please upload it via the Admin Panel."
        )
    logger.info("Loading dataset from %s", path)
    df = pd.read_csv(path)
    logger.info("Loaded dataset with shape %s", df.shape)
    return df


def train_models() -> Tuple[Pipeline, Dict[str, float], Dict[str, np.ndarray]]:
    df = load_dataset()

    X_processed, y, preprocessor = build_preprocessing_pipeline(df, None, None)

    # Use stratified split only when every class has at least 2 samples
    class_counts = np.bincount(y) if y.ndim == 1 and np.issubdtype(y.dtype, np.integer) else None
    can_stratify = (
        class_counts is not None
        and len(class_counts) > 1
        and np.min(class_counts[class_counts > 0]) >= 2
    )

    stratify_param = y if can_stratify else None

    X_train, X_test, y_train, y_test = train_test_split(
        X_processed,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=stratify_param,
    )

    results: Dict[str, float] = {}
    analytics: Dict[str, np.ndarray] = {}

    models: Dict[str, Pipeline] = {}

    models["log_reg"] = Pipeline(
        steps=[
            ("scaler", StandardScaler(with_mean=False)),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    models["random_forest"] = Pipeline(
        steps=[
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    models["xgboost"] = Pipeline(
        steps=[
            (
                "clf",
                XGBClassifier(
                    n_estimators=300,
                    learning_rate=0.05,
                    max_depth=6,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    objective="multi:softprob",
                    eval_metric="mlogloss",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    best_model_name = None
    best_accuracy = -np.inf
    best_pipeline: Pipeline | None = None

    for name, model_pipeline in models.items():
        logger.info("Training model: %s", name)
        model_pipeline.fit(X_train, y_train)
        y_pred = model_pipeline.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        results[name] = acc
        logger.info("Model %s accuracy: %.4f", name, acc)

        report = classification_report(y_test, y_pred, output_dict=False)
        cm = confusion_matrix(y_test, y_pred)
        logger.info("Classification report for %s:\n%s", name, report)
        analytics[f"{name}_confusion_matrix"] = cm

        if acc > best_accuracy:
            best_accuracy = acc
            best_model_name = name
            best_pipeline = model_pipeline

    if best_pipeline is None or best_model_name is None:
        raise RuntimeError("Failed to train any model.")

    logger.info("Best model selected: %s with accuracy %.4f", best_model_name, best_accuracy)

    full_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            *best_pipeline.steps,
        ]
    )
    full_pipeline.fit(df.drop(columns=[df.columns[-1]]), y)

    joblib.dump(full_pipeline, MODEL_PATH)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    logger.info("Saved model to %s and preprocessor to %s", MODEL_PATH, PREPROCESSOR_PATH)

    feature_importance = None
    clf = getattr(best_pipeline, "named_steps", {}).get("clf")
    if clf is not None and hasattr(clf, "feature_importances_"):
        feature_importance = clf.feature_importances_
        analytics["feature_importance"] = feature_importance

    return full_pipeline, results, analytics


def train_if_needed() -> Tuple[Pipeline, Dict[str, float], Dict[str, np.ndarray]]:
    ensure_directories()
    if os.path.exists(MODEL_PATH) and os.path.exists(PREPROCESSOR_PATH):
        logger.info("Model artifacts already exist. Loading from disk.")
        model: Pipeline = joblib.load(MODEL_PATH)
        return model, {}, {}

    logger.info("Model artifacts not found. Starting training.")
    return train_models()


if __name__ == "__main__":
    try:
        train_models()
    except Exception as exc:
        logger.exception("Training failed: %s", exc)
        raise

