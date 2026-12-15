"""Integration tests for V2 and V3 fraud detection models."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from fraud_core import prepare, decisions


# Project root directory
ROOT = Path(__file__).resolve().parents[1]


# Saved model paths
MODEL_PATHS = {
    "V2": ROOT / "models" / "fraud.joblib",
    "V3": ROOT / "models_v3" / "fraud.joblib"
}


# Load each model once for the test session
@pytest.fixture(scope="session", params=["V2", "V3"])
def model_bundle(request):

    path = MODEL_PATHS[request.param]

    assert path.exists(), f"Model not found: {path}"

    bundle = joblib.load(path)

    return bundle


# Load sample transactions
@pytest.fixture(scope="session")
def sample_data():

    path = ROOT / "sample_transactions.csv"

    assert path.exists(), "Sample dataset not found."

    return pd.read_csv(path)


# Prepare model input
@pytest.fixture(scope="session")
def model_input(model_bundle, sample_data):

    return prepare(
        sample_data,
        model_bundle["features"]
    )


# Generate batch prediction scores
@pytest.fixture(scope="session")
def fraud_scores(model_bundle, model_input):

    model = model_bundle["model"]

    return model.predict_proba(model_input)[:, 1]


# ==================================================
# TEST 1: MODEL BUNDLE STRUCTURE
# ==================================================

def test_model_bundle_structure(model_bundle):

    required_keys = {
        "model",
        "threshold",
        "features"
    }

    assert required_keys.issubset(model_bundle.keys())


# ==================================================
# TEST 2: MODEL PREDICTION METHOD
# ==================================================

def test_model_prediction_method(model_bundle):

    model = model_bundle["model"]

    assert callable(
        getattr(model, "predict_proba", None)
    )

    assert list(model.classes_) == [0, 1]


# ==================================================
# TEST 3: SAVED THRESHOLD
# ==================================================

def test_saved_threshold(model_bundle):

    threshold = model_bundle["threshold"]

    assert np.isfinite(threshold)

    assert 0 <= threshold <= 1


# ==================================================
# TEST 4: FEATURE COMPATIBILITY
# ==================================================

def test_feature_compatibility(model_bundle, sample_data):

    features = model_bundle["features"]

    assert len(features) == 30

    assert set(features).issubset(sample_data.columns)


# ==================================================
# TEST 5: PREPARED INPUT
# ==================================================

def test_prepared_input(model_bundle, model_input):

    assert model_input.shape == (100, 30)

    assert list(model_input.columns) == list(
        model_bundle["features"]
    )

    assert np.isfinite(model_input.to_numpy()).all()


# ==================================================
# TEST 6: BATCH PREDICTION DIMENSIONS
# ==================================================

def test_batch_prediction_shape(fraud_scores):

    assert fraud_scores.shape == (100,)


# ==================================================
# TEST 7: FRAUD SCORE RANGE
# ==================================================

def test_fraud_score_range(fraud_scores):

    assert np.all(fraud_scores >= 0)

    assert np.all(fraud_scores <= 1)


# ==================================================
# TEST 8: FINITE PREDICTION SCORES
# ==================================================

def test_finite_predictions(fraud_scores):

    assert np.isfinite(fraud_scores).all()


# ==================================================
# TEST 9: PREDICTION CONSISTENCY
# ==================================================

def test_prediction_consistency(
    model_bundle,
    model_input,
    fraud_scores
):

    model = model_bundle["model"]

    repeated_scores = model.predict_proba(
        model_input
    )[:, 1]

    np.testing.assert_allclose(
        fraud_scores,
        repeated_scores,
        rtol=1e-6,
        atol=1e-8
    )


# ==================================================
# TEST 10: SINGLE TRANSACTION PREDICTION
# ==================================================

def test_single_transaction(
    model_bundle,
    model_input,
    fraud_scores
):

    model = model_bundle["model"]

    single_transaction = model_input.iloc[[0]]

    score = model.predict_proba(
        single_transaction
    )[:, 1]

    assert score.shape == (1,)

    assert 0 <= score[0] <= 1

    assert score[0] == pytest.approx(
        fraud_scores[0],
        rel=1e-6,
        abs=1e-8
    )


# ==================================================
# TEST 11: DECISION CONSISTENCY
# ==================================================

def test_decision_consistency(
    model_bundle,
    fraud_scores
):

    threshold = model_bundle["threshold"]

    result = decisions(
        fraud_scores,
        threshold
    )

    expected = np.where(
        fraud_scores >= threshold,
        "Review",
        "Not flagged"
    )

    np.testing.assert_array_equal(
        result["decision"].to_numpy(),
        expected
    )


# ==================================================
# TEST 12: END-TO-END FRAUD SCREENING
# ==================================================

def test_end_to_end_pipeline(
    model_bundle,
    sample_data
):

    model = model_bundle["model"]
    features = model_bundle["features"]
    threshold = model_bundle["threshold"]

    # Step 1: Validate input
    X = prepare(sample_data, features)

    # Step 2: Generate predictions
    scores = model.predict_proba(X)[:, 1]

    # Step 3: Generate screening decisions
    result = decisions(scores, threshold)

    # Step 4: Verify output
    assert len(result) == len(sample_data)

    assert list(result.columns) == [
        "transaction_id",
        "fraud_score",
        "decision",
        "priority"
    ]

    assert result["transaction_id"].is_unique

    assert not result.isnull().any().any()

    assert result["decision"].isin([
        "Review",
        "Not flagged"
    ]).all()

    assert result["priority"].isin([
        "Low",
        "Elevated",
        "High"
    ]).all()

    assert result["transaction_id"].tolist() == list(
        range(1, len(sample_data) + 1)
    )

    np.testing.assert_allclose(
        result["fraud_score"].to_numpy(),
        scores
    )
    