"""Core utilities for fraud screening and model evaluation."""

from typing import Sequence

import numpy as np
import pandas as pd
import pytest


def prepare(
    frame: pd.DataFrame,
    features: Sequence[str]
) -> pd.DataFrame:
    """Validate and prepare transaction features."""

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    features = list(features)

    if not features:
        raise ValueError("Feature list cannot be empty.")

    if len(features) != len(set(features)):
        raise ValueError("Duplicate feature names.")

    if frame.columns.duplicated().any():
        raise ValueError("Duplicate input column names.")

    missing = set(features) - set(frame.columns)

    if missing:
        raise ValueError(
            "Missing columns: " + ", ".join(sorted(missing))
        )

    X = frame[features].apply(
        pd.to_numeric,
        errors="raise"
    )

    if X.empty:
        raise ValueError("Input data cannot be empty.")

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError(
            "Provide nonempty finite numeric features."
        )

    return X


def decisions(
    scores: Sequence[float],
    threshold: float
) -> pd.DataFrame:
    """Convert fraud scores into screening decisions."""

    threshold = float(threshold)

    if not np.isfinite(threshold):
        raise ValueError("Threshold must be finite.")

    if not 0 <= threshold <= 1:
        raise ValueError(
            "Threshold must be between 0 and 1."
        )

    scores = np.asarray(scores, dtype=float)

    if scores.ndim != 1:
        raise ValueError(
            "Scores must be a one-dimensional array."
        )

    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite.")

    if np.any((scores < 0) | (scores > 1)):
        raise ValueError(
            "Fraud scores must be between 0 and 1."
        )

    decision_labels = np.where(
        scores >= threshold,
        "Review",
        "Not flagged"
    )

    priority_labels = np.select(
        [
            scores >= threshold,
            scores >= threshold / 2
        ],
        [
            "High",
            "Elevated"
        ],
        default="Low"
    )

    return pd.DataFrame({
        "transaction_id": np.arange(
            1, len(scores) + 1
        ),
        "fraud_score": scores,
        "decision": decision_labels,
        "priority": priority_labels
    })


def cost(
    cm: Sequence[Sequence[float]],
    fp_cost: float,
    fn_cost: float
) -> float:
    """Calculate total misclassification cost."""

    cm = np.asarray(cm, dtype=float)

    if cm.shape != (2, 2):
        raise ValueError(
            "Confusion matrix must have shape (2, 2)."
        )

    if not np.isfinite(cm).all():
        raise ValueError(
            "Confusion matrix must contain finite values."
        )

    if np.any(cm < 0):
        raise ValueError(
            "Confusion matrix cannot contain negative values."
        )

    fp_cost = float(fp_cost)
    fn_cost = float(fn_cost)

    if not np.isfinite([fp_cost, fn_cost]).all():
        raise ValueError("Costs must be finite.")

    if fp_cost < 0 or fn_cost < 0:
        raise ValueError("Costs cannot be negative.")

    false_positives = cm[0, 1]
    false_negatives = cm[1, 0]

    total_cost = (
        false_positives * fp_cost
        + false_negatives * fn_cost
    )

    return float(total_cost)
