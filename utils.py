import logging
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

from config import TEXT_COLUMN, TARGET_COLUMN


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("co2_system")


def detect_schema(df: pd.DataFrame) -> dict:
    logger.info("Starting schema detection.")
    info = {
        "numeric_cols": [],
        "categorical_cols": [],
        "text_cols": [],
        "id_like_cols": [],
        "high_null_cols": [],
        "constant_cols": [],
        "target_col": None,
        "text_col": None,
    }

    n_rows = len(df)
    if n_rows == 0:
        logger.warning("Empty dataframe received for schema detection.")
        return info

    # Target detection
    if TARGET_COLUMN in df.columns:
        info["target_col"] = TARGET_COLUMN
    else:
        for col in df.columns:
            if "co2" in col.lower() or "emission" in col.lower():
                info["target_col"] = col
                break

    # Text column detection
    if TEXT_COLUMN in df.columns:
        info["text_col"] = TEXT_COLUMN
    else:
        object_cols = df.select_dtypes(include=["object"]).columns.tolist()
        if object_cols:
            text_scores = {}
            for col in object_cols:
                sample = df[col].dropna().astype(str).head(50)
                avg_len = sample.apply(len).mean() if not sample.empty else 0
                text_scores[col] = avg_len
            if text_scores:
                info["text_col"] = max(text_scores, key=text_scores.get)

    for col, dtype in df.dtypes.items():
        null_ratio = df[col].isna().mean()
        nunique = df[col].nunique(dropna=True)

        if null_ratio > 0.5:
            info["high_null_cols"].append(col)
            continue

        if nunique <= 1:
            info["constant_cols"].append(col)
            continue

        if nunique >= 0.95 * n_rows:
            info["id_like_cols"].append(col)
            continue

        if pd.api.types.is_numeric_dtype(dtype):
            if col != info["target_col"]:
                info["numeric_cols"].append(col)
        elif pd.api.types.is_object_dtype(dtype) or pd.api.types.is_categorical_dtype(
            dtype
        ):
            if col != info["target_col"] and col != info["text_col"]:
                info["categorical_cols"].append(col)
            elif col == info["text_col"]:
                info["text_cols"].append(col)
        else:
            logger.info("Treating column %s as categorical (fallback).", col)
            if col != info["target_col"] and col != info["text_col"]:
                info["categorical_cols"].append(col)

    logger.info("Detected schema: %s", info)
    return info


def build_preprocessing_pipeline(
    df: pd.DataFrame, text_col: Optional[str], target_col: Optional[str]
) -> Tuple[np.ndarray, np.ndarray, ColumnTransformer]:
    logger.info("Building preprocessing pipeline.")

    schema = detect_schema(df)
    text_col = text_col or schema.get("text_col")
    target_col = target_col or schema.get("target_col")

    drop_cols: List[str] = []
    drop_cols.extend(schema.get("id_like_cols", []))
    drop_cols.extend(schema.get("high_null_cols", []))
    drop_cols.extend(schema.get("constant_cols", []))

    drop_cols = sorted(set(c for c in drop_cols if c in df.columns))

    if drop_cols:
        logger.info("Dropping columns: %s", drop_cols)
        df = df.drop(columns=drop_cols)

    if target_col is None or target_col not in df.columns:
        raise ValueError("Target column could not be detected in dataframe.")

    y = df[target_col]
    X = df.drop(columns=[target_col])

    is_text_only = (
        text_col is not None
        and text_col in X.columns
        and len(X.columns) == 1
        and X[text_col].dtype == "object"
    )

    transformers = []

    if is_text_only:
        logger.info("Detected TEXT + TARGET only dataset. Using NLP pipeline.")
        transformers.append(
            (
                "text",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english" if len(df) > 500 else None,
                ),
                text_col,
            )
        )
    else:
        logger.info("Detected mixed feature dataset. Using ColumnTransformer.")
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = X.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()

        if text_col and text_col in categorical_cols:
            categorical_cols = [c for c in categorical_cols if c != text_col]

        if numeric_cols:
            transformers.append(
                (
                    "num",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="median")),
                        ]
                    ),
                    numeric_cols,
                )
            )

        if categorical_cols:
            low_card_cols = []
            high_card_cols = []
            for col in categorical_cols:
                card = X[col].nunique(dropna=True)
                if card <= 20:
                    low_card_cols.append(col)
                else:
                    high_card_cols.append(col)

            if low_card_cols:
                transformers.append(
                    (
                        "low_card_cat",
                        Pipeline(
                            steps=[
                                ("imputer", SimpleImputer(strategy="most_frequent")),
                                ("onehot", OneHotEncoder(handle_unknown="ignore")),
                            ]
                        ),
                        low_card_cols,
                    )
                )

            if high_card_cols:
                transformers.append(
                    (
                        "high_card_cat",
                        Pipeline(
                            steps=[
                                ("imputer", SimpleImputer(strategy="most_frequent")),
                                (
                                    "label",
                                    OrdinalEncoder(
                                        handle_unknown="use_encoded_value",
                                        unknown_value=-1,
                                    ),
                                ),
                            ]
                        ),
                        high_card_cols,
                    )
                )

        if text_col and text_col in X.columns:
            logger.info("Adding text TF-IDF transformer for text column: %s", text_col)
            transformers.append(
                (
                    "text",
                    TfidfVectorizer(
                        lowercase=True,
                        stop_words="english" if len(df) > 500 else None,
                    ),
                    text_col,
                )
            )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )

    logger.info("Fitting preprocessing pipeline.")
    X_processed = preprocessor.fit_transform(X)

    # Target encoding logic
    if np.issubdtype(y.dtype, np.number):
        # For highly granular numeric targets, bin into quantiles for stable classification
        if y.nunique(dropna=True) > 50:
            logger.info(
                "Numeric target with many unique values detected (%d). "
                "Binning into quantile-based classes.",
                y.nunique(dropna=True),
            )
            n_bins = min(20, max(2, int(np.sqrt(len(y)))))
            y_binned = pd.qcut(
                y,
                q=n_bins,
                duplicates="drop",
            )
            y = y_binned.astype("category").cat.codes
        else:
            logger.info("Using numeric target as-is without encoding.")
            y = y.to_numpy()
    else:
        logger.info("Encoding non-numeric target as category codes.")
        y = y.astype("category").cat.codes

    return X_processed, np.array(y), preprocessor

