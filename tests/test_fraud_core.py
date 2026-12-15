import numpy as np
import pandas as pd
import pytest

from fraud_core import prepare, decisions, cost


# Test 1: Valid input
def test_prepare_valid_input():
    frame = pd.DataFrame({
        "Time": [100, 200],
        "Amount": [50, 100]
    })

    result = prepare(frame, ["Time", "Amount"])

    assert result.shape == (2, 2)


# Test 2: Missing columns
def test_prepare_missing_column():
    frame = pd.DataFrame({
        "Time": [100]
    })

    with pytest.raises(ValueError):
        prepare(frame, ["Time", "Amount"])


# Test 3: Empty input
def test_prepare_empty_dataframe():
    frame = pd.DataFrame(
        columns=["Time", "Amount"]
    )

    with pytest.raises(ValueError):
        prepare(frame, ["Time", "Amount"])


# Test 4: Invalid numerical input
def test_prepare_invalid_input():
    frame = pd.DataFrame({
        "Time": [100],
        "Amount": ["invalid"]
    })

    with pytest.raises(ValueError):
        prepare(frame, ["Time", "Amount"])


# Test 5: Missing numerical values
def test_prepare_nan():
    frame = pd.DataFrame({
        "Time": [100],
        "Amount": [np.nan]
    })

    with pytest.raises(ValueError):
        prepare(frame, ["Time", "Amount"])


# Test 6: Fraud decisions
def test_decisions():
    result = decisions([0.1, 0.8], 0.5)

    assert result["decision"].tolist() == [
        "Not flagged",
        "Review"
    ]


# Test 7: Threshold boundary
def test_threshold_boundary():
    result = decisions([0.49, 0.5, 0.51], 0.5)

    assert result["decision"].tolist() == [
        "Not flagged",
        "Review",
        "Review"
    ]


# Test 8: Priority levels
def test_priority():
    result = decisions([0.1, 0.3, 0.8], 0.5)

    assert result["priority"].tolist() == [
        "Low",
        "Elevated",
        "High"
    ]


# Test 9: V2 model cost
def test_v2_cost():
    cm = [[56626, 25], [19, 76]]

    assert cost(cm, 1, 10) == 215


# Test 10: V3 model cost
def test_v3_cost():
    cm = [[56642, 9], [22, 73]]

    assert cost(cm, 1, 10) == 229
# V5.2: Defensive programming tests


@pytest.mark.parametrize("threshold", [
    -0.1,
    1.1,
    np.nan,
    np.inf
])
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        decisions([0.1, 0.8], threshold)


@pytest.mark.parametrize("scores", [
    [-0.1, 0.5],
    [0.5, 1.1],
    [np.nan, 0.5],
    [np.inf, 0.5]
])
def test_invalid_scores(scores):
    with pytest.raises(ValueError):
        decisions(scores, 0.5)


def test_multidimensional_scores():
    with pytest.raises(ValueError):
        decisions([[0.1, 0.8]], 0.5)


def test_duplicate_columns():
    frame = pd.DataFrame(
        [[100, 200]],
        columns=["Time", "Time"]
    )

    with pytest.raises(ValueError):
        prepare(frame, ["Time"])


def test_duplicate_features():
    frame = pd.DataFrame({
        "Time": [100]
    })

    with pytest.raises(ValueError):
        prepare(frame, ["Time", "Time"])


def test_empty_feature_list():
    frame = pd.DataFrame({
        "Time": [100]
    })

    with pytest.raises(ValueError):
        prepare(frame, [])


def test_infinite_input():
    frame = pd.DataFrame({
        "Time": [100],
        "Amount": [np.inf]
    })

    with pytest.raises(ValueError):
        prepare(frame, ["Time", "Amount"])


@pytest.mark.parametrize("fp_cost, fn_cost", [
    (-1, 10),
    (1, -10),
    (np.nan, 10),
    (1, np.inf)
])
def test_invalid_costs(fp_cost, fn_cost):
    cm = [[100, 5], [3, 20]]

    with pytest.raises(ValueError):
        cost(cm, fp_cost, fn_cost)


def test_invalid_confusion_matrix():
    with pytest.raises(ValueError):
        cost([[100, 5, 3]], 1, 10)


def test_negative_confusion_matrix():
    with pytest.raises(ValueError):
        cost([[100, -5], [3, 20]], 1, 10)


def test_nonfinite_confusion_matrix():
    with pytest.raises(ValueError):
        cost([[100, np.nan], [3, 20]], 1, 10)


def test_empty_scores():
    result = decisions([], 0.5)

    assert result.empty


def test_zero_threshold():
    result = decisions([0.0, 0.5, 1.0], 0)

    assert (result["decision"] == "Review").all()


def test_maximum_threshold():
    result = decisions([0.0, 0.5, 1.0], 1)

    assert result["decision"].tolist() == [
        "Not flagged",
        "Not flagged",
        "Review"
    ]
def test_prepare_invalid_dataframe_type():
    with pytest.raises(TypeError, match="Input must be a pandas DataFrame"):
        prepare([1, 2, 3], ["Amount"])