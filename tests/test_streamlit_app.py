"""Automated UI tests for FraudGuard AI."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]

APP_PATH = ROOT / "app_v4.py"

V2 = "V2 • Baseline"
V3 = "V3 • Calibrated ensemble"

MODEL_PATHS = {
    V2: ROOT / "models" / "fraud.joblib",
    V3: ROOT / "models_v3" / "fraud.joblib",
}

DEMO_PATH = ROOT / "synthetic_demo.csv"

PAGES = [
    "Overview",
    "Screen transactions",
    "Model comparison",
    "Cost analysis",
    "Explainability",
    "Data analytics",
    "About",
]


# ==================================================
# REUSABLE TEST HELPERS
# ==================================================

def assert_healthy(app):
    """Check that the application has no displayed errors."""

    assert len(app.exception) == 0
    assert len(app.error) == 0


def find_widget(widgets, label):
    """Find a widget using its visible label."""

    for widget in widgets:
        if widget.label == label:
            return widget

    raise AssertionError(f"Widget not found: {label}")


def get_metric(app, label):
    """Retrieve a displayed metric value."""

    return find_widget(app.metric, label).value


def open_page(app, page):
    """Navigate to a workspace page."""

    find_widget(
        app.sidebar.radio,
        "Workspace"
    ).set_value(page)

    app.run()

    assert_healthy(app)

    return app


def select_model(app, version):
    """Switch the active fraud detection model."""

    find_widget(
        app.sidebar.selectbox,
        "Active model"
    ).set_value(version)

    app.run()

    assert_healthy(app)

    return app


def get_threshold(app):
    """Retrieve the active review threshold."""

    return float(
        find_widget(
            app.slider,
            "Review threshold"
        ).value
    )


def expected_predictions(version, threshold):
    """Calculate expected results directly from the saved model."""

    model_path = MODEL_PATHS[version]

    assert model_path.exists(), "Model file not found."
    assert DEMO_PATH.exists(), "Synthetic demo file not found."

    bundle = joblib.load(model_path)

    model = bundle["model"]
    features = bundle["features"]

    frame = pd.read_csv(DEMO_PATH)

    X = frame[features].apply(
        pd.to_numeric,
        errors="raise"
    )

    scores = model.predict_proba(X)[:, 1]

    return pd.DataFrame({
        "transaction_id": np.arange(1, len(X) + 1),

        "fraud_score": scores,

        "decision": np.where(
            scores >= threshold,
            "Review",
            "Not flagged"
        ),

        "priority": np.select(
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
    })


@pytest.fixture
def app():
    """Start a fresh Streamlit application."""

    instance = AppTest.from_file(
        str(APP_PATH),
        default_timeout=60
    )

    instance.run()

    assert_healthy(instance)

    return instance


# ==================================================
# TEST 1: APPLICATION STARTUP
# ==================================================

def test_application_startup(app):

    assert app.title[0].value == "Overview"

    assert_healthy(app)


# ==================================================
# TEST 2: V2 OVERVIEW
# ==================================================

def test_v2_overview(app):

    select_model(app, V2)

    assert get_metric(app, "AP") == "81.67%"

    assert get_metric(app, "ROC-AUC") == "97.03%"

    assert get_metric(app, "Precision") == "75.25%"

    assert get_metric(app, "Recall") == "80.00%"

    assert get_metric(app, "F1") == "77.55%"


# ==================================================
# TEST 3: V3 OVERVIEW
# ==================================================

def test_v3_overview(app):

    select_model(app, V3)

    assert get_metric(app, "AP") == "81.15%"

    assert get_metric(app, "ROC-AUC") == "96.39%"

    assert get_metric(app, "Precision") == "89.02%"

    assert get_metric(app, "Recall") == "76.84%"

    assert get_metric(app, "F1") == "82.49%"


# ==================================================
# TEST 4: WORKSPACE NAVIGATION
# ==================================================

@pytest.mark.parametrize("page", PAGES)
def test_workspace_navigation(app, page):

    open_page(app, page)

    assert app.title[0].value == page


# ==================================================
# TEST 5 AND 6: SYNTHETIC DEMO SCREENING
# ==================================================

@pytest.mark.parametrize("version", [V2, V3])
def test_demo_screening(app, version):

    select_model(app, version)

    open_page(app, "Screen transactions")

    total = int(
        get_metric(app, "Transactions")
    )

    review = int(
        get_metric(app, "Review")
    )

    not_flagged = int(
        get_metric(app, "Not flagged")
    )

    threshold = get_threshold(app)

    expected = expected_predictions(
        version,
        threshold
    )

    expected_review = int(
        (expected["decision"] == "Review").sum()
    )

    expected_not_flagged = int(
        (expected["decision"] == "Not flagged").sum()
    )

    result = app.dataframe[0].value

    # Validate transaction counts.

    assert total == len(expected)

    assert total == 100

    assert review + not_flagged == total

    assert review == expected_review

    assert not_flagged == expected_not_flagged

    assert len(result) == total

    # Validate output columns.

    assert list(result.columns) == [
        "transaction_id",
        "fraud_score",
        "decision",
        "priority"
    ]

    # Validate transaction identifiers.

    assert result["transaction_id"].is_unique

    assert result["transaction_id"].notna().all()

    # Validate fraud scores.

    assert result["fraud_score"].notna().all()

    assert np.isfinite(result["fraud_score"]).all()

    assert result["fraud_score"].between(0, 1).all()

    # Sort both results by transaction ID.

    actual_sorted = result.sort_values(
        "transaction_id"
    ).reset_index(drop=True)

    expected_sorted = expected.sort_values(
        "transaction_id"
    ).reset_index(drop=True)

    # Compare application scores with direct model predictions.

    np.testing.assert_allclose(
        actual_sorted["fraud_score"].to_numpy(),
        expected_sorted["fraud_score"].to_numpy(),
        rtol=1e-6,
        atol=1e-8
    )

    # Verify transaction IDs, decisions and priorities.

    assert (
        actual_sorted["transaction_id"].tolist()
        == expected_sorted["transaction_id"].tolist()
    )

    assert (
        actual_sorted["decision"].tolist()
        == expected_sorted["decision"].tolist()
    )

    assert (
        actual_sorted["priority"].tolist()
        == expected_sorted["priority"].tolist()
    )


# ==================================================
# TEST 7: REVIEW FILTER
# ==================================================

def test_review_filter(app):

    select_model(app, V2)

    open_page(app, "Screen transactions")

    threshold = get_threshold(app)

    expected = expected_predictions(
        V2,
        threshold
    )

    expected_review = expected[
        expected["decision"] == "Review"
    ]

    find_widget(
        app.selectbox,
        "Decision"
    ).set_value("Review")

    app.run()

    assert_healthy(app)

    result = app.dataframe[0].value

    # Verify filtered transaction count.

    assert len(result) == len(expected_review)

    assert len(result) == int(
        get_metric(app, "Review")
    )

    # Verify all displayed decisions.

    assert (
        result["decision"] == "Review"
    ).all()

    # Verify threshold consistency.

    assert (
        result["fraud_score"] >= threshold
    ).all()

    # Verify that no expected transaction is missing.

    assert set(result["transaction_id"]) == set(
        expected_review["transaction_id"]
    )


# ==================================================
# TEST 8: NOT FLAGGED FILTER
# ==================================================

def test_not_flagged_filter(app):

    select_model(app, V2)

    open_page(app, "Screen transactions")

    threshold = get_threshold(app)

    expected = expected_predictions(
        V2,
        threshold
    )

    expected_not_flagged = expected[
        expected["decision"] == "Not flagged"
    ]

    find_widget(
        app.selectbox,
        "Decision"
    ).set_value("Not flagged")

    app.run()

    assert_healthy(app)

    result = app.dataframe[0].value

    # Verify filtered transaction count.

    assert len(result) == len(expected_not_flagged)

    assert len(result) == int(
        get_metric(app, "Not flagged")
    )

    # Verify all displayed decisions.

    assert (
        result["decision"] == "Not flagged"
    ).all()

    # Verify threshold consistency.

    assert (
        result["fraud_score"] < threshold
    ).all()

    # Verify that no expected transaction is missing.

    assert set(result["transaction_id"]) == set(
        expected_not_flagged["transaction_id"]
    )


# ==================================================
# TEST 9: TRANSACTION SEARCH
# ==================================================

def test_transaction_search(app):

    open_page(app, "Screen transactions")

    find_widget(
        app.text_input,
        "Transaction ID contains"
    ).set_value("79")

    app.run()

    assert_healthy(app)

    result = app.dataframe[0].value

    assert len(result) == 1

    assert int(
        result.iloc[0]["transaction_id"]
    ) == 79


# ==================================================
# TEST 10: ZERO THRESHOLD
# ==================================================

def test_zero_threshold(app):

    open_page(app, "Screen transactions")

    find_widget(
        app.slider,
        "Review threshold"
    ).set_value(0.0)

    app.run()

    assert_healthy(app)

    total = int(
        get_metric(app, "Transactions")
    )

    assert int(
        get_metric(app, "Review")
    ) == total

    assert int(
        get_metric(app, "Not flagged")
    ) == 0

    result = app.dataframe[0].value

    assert (
        result["decision"] == "Review"
    ).all()


# ==================================================
# TEST 11: MAXIMUM THRESHOLD
# ==================================================

def test_maximum_threshold(app):

    select_model(app, V2)

    open_page(app, "Screen transactions")

    find_widget(
        app.slider,
        "Review threshold"
    ).set_value(1.0)

    app.run()

    assert_healthy(app)

    expected = expected_predictions(
        V2,
        1.0
    )

    expected_review = int(
        (expected["fraud_score"] >= 1.0).sum()
    )

    total = len(expected)

    assert int(
        get_metric(app, "Review")
    ) == expected_review

    assert int(
        get_metric(app, "Not flagged")
    ) == total - expected_review


# ==================================================
# TEST 12: SINGLE TRANSACTION
# ==================================================

def test_single_transaction_screening(app):

    select_model(app, V2)

    open_page(app, "Screen transactions")

    find_widget(
        app.radio,
        "Input"
    ).set_value("Single transaction")

    app.run()

    assert_healthy(app)

    find_widget(
        app.selectbox,
        "Input preset"
    ).set_value("Demo row 1")

    app.run()

    find_widget(
        app.button,
        "Screen"
    ).click()

    app.run()

    assert_healthy(app)

    assert int(
        get_metric(app, "Transactions")
    ) == 1

    score = float(
        get_metric(app, "Fraud score")
    )

    assert 0 <= score <= 1

    result = app.dataframe[0].value

    assert len(result) == 1

    threshold = get_threshold(app)

    expected = expected_predictions(
        V2,
        threshold
    ).iloc[0]

    assert np.isclose(
        score,
        expected["fraud_score"],
        rtol=1e-6,
        atol=1e-8
    )

    assert (
        result.iloc[0]["decision"]
        == expected["decision"]
    )


# ==================================================
# TEST 13: MODEL COMPARISON
# ==================================================

def test_model_comparison(app):

    open_page(app, "Model comparison")

    comparison = app.dataframe[0].value

    assert len(comparison) == 2

    assert "AP" in comparison.columns

    assert "ROC-AUC" in comparison.columns

    assert "Precision" in comparison.columns

    assert "Recall" in comparison.columns

    assert "F1" in comparison.columns


# ==================================================
# TEST 14: DEFAULT COST ANALYSIS
# ==================================================

def test_default_cost_analysis(app):

    open_page(app, "Cost analysis")

    assert get_metric(app, V2) == "215.00 units"

    assert get_metric(app, V3) == "229.00 units"


# ==================================================
# TEST 15: DYNAMIC COST ANALYSIS
# ==================================================

def test_dynamic_cost_analysis(app):

    open_page(app, "Cost analysis")

    find_widget(
        app.number_input,
        "False positive cost"
    ).set_value(2.0)

    find_widget(
        app.number_input,
        "False negative cost"
    ).set_value(5.0)

    app.run()

    assert_healthy(app)

    assert get_metric(app, V2) == "145.00 units"

    assert get_metric(app, V3) == "128.00 units"


# ==================================================
# TEST 16: EXPLAINABILITY
# ==================================================

def test_explainability_page(app):

    open_page(app, "Explainability")

    headings = [
        heading.value
        for heading in app.subheader
    ]

    assert "Global permutation importance (V3)" in headings

    assert "Local SHAP" in headings


# ==================================================
# TEST 17: DATA ANALYTICS
# ==================================================

def test_data_analytics(app):

    open_page(app, "Data analytics")

    assert get_metric(
        app,
        "Original rows"
    ) == "284,807"

    assert get_metric(
        app,
        "Duplicates removed"
    ) == "1,081"

    assert get_metric(
        app,
        "Training fraud rate"
    ) == "0.167%"


# ==================================================
# TEST 18: ABOUT PAGE
# ==================================================

def test_about_page(app):

    open_page(app, "About")

    assert app.title[0].value == "About"

    assert_healthy(app)