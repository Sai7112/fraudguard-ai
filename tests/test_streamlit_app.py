"""Automated UI tests for FraudGuard AI."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]

APP_PATH = ROOT / "app_v4.py"

V2 = "V2 • Baseline"
V3 = "V3 • Calibrated ensemble"

PAGES = [
    "Overview",
    "Screen transactions",
    "Model comparison",
    "Cost analysis",
    "Explainability",
    "Data analytics",
    "About"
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
# TEST 5 AND 6: DEMO SCREENING
# ==================================================

@pytest.mark.parametrize("version", [V2, V3])
def test_demo_screening(app, version):

    select_model(app, version)

    open_page(app, "Screen transactions")

    total = int(get_metric(app, "Transactions"))

    review = int(get_metric(app, "Review"))

    not_flagged = int(
        get_metric(app, "Not flagged")
    )

    assert total == 100

    assert review + not_flagged == total

    assert review == 9

    assert not_flagged == 91

    assert len(app.dataframe[0].value) == total


# ==================================================
# TEST 7: REVIEW FILTER
# ==================================================

def test_review_filter(app):

    open_page(app, "Screen transactions")

    find_widget(
        app.selectbox,
        "Decision"
    ).set_value("Review")

    app.run()

    assert_healthy(app)

    result = app.dataframe[0].value

    assert len(result) == 9

    assert (result["decision"] == "Review").all()


# ==================================================
# TEST 8: NOT FLAGGED FILTER
# ==================================================

def test_not_flagged_filter(app):

    open_page(app, "Screen transactions")

    find_widget(
        app.selectbox,
        "Decision"
    ).set_value("Not flagged")

    app.run()

    assert_healthy(app)

    result = app.dataframe[0].value

    assert len(result) == 91

    assert (
        result["decision"] == "Not flagged"
    ).all()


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

    assert int(result.iloc[0]["transaction_id"]) == 79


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

    assert int(get_metric(app, "Review")) == 100

    assert int(get_metric(app, "Not flagged")) == 0


# ==================================================
# TEST 11: MAXIMUM THRESHOLD
# ==================================================

def test_maximum_threshold(app):

    open_page(app, "Screen transactions")

    find_widget(
        app.slider,
        "Review threshold"
    ).set_value(1.0)

    app.run()

    assert_healthy(app)

    result = app.dataframe[0].value

    expected = int(
        (result["fraud_score"] >= 1.0).sum()
    )

    assert int(get_metric(app, "Review")) == expected


# ==================================================
# TEST 12: SINGLE TRANSACTION
# ==================================================

def test_single_transaction_screening(app):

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

    assert int(get_metric(app, "Transactions")) == 1

    score = float(get_metric(app, "Fraud score"))

    assert 0 <= score <= 1

    assert len(app.dataframe[0].value) == 1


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
        app, "Original rows"
    ) == "284,807"

    assert get_metric(
        app, "Duplicates removed"
    ) == "1,081"

    assert get_metric(
        app, "Training fraud rate"
    ) == "0.167%"


# ==================================================
# TEST 18: ABOUT PAGE
# ==================================================

def test_about_page(app):

    open_page(app, "About")

    assert app.title[0].value == "About"

    assert_healthy(app)