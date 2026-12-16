# FraudGuard AI — Credit Card Fraud Detection

[![CI](https://github.com/Sai7112/fraudguard-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/Sai7112/fraudguard-ai/actions/workflows/ci.yml)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://fraudguard-ai-skr.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.11-blue)
![Tests](https://img.shields.io/badge/Tests-83%20Passed-brightgreen)
![Core Coverage](https://img.shields.io/badge/Core%20Coverage-100%25-brightgreen)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Ensemble-orange)
![Explainability](https://img.shields.io/badge/Explainability-SHAP-purple)

## Project Overview

FraudGuard AI is an end-to-end machine learning project designed to identify potentially fraudulent credit card transactions using ensemble learning, probability calibration, threshold optimization and explainable artificial intelligence.

I developed this project to explore the practical challenges of highly imbalanced classification, model evaluation, fraud screening, explainability and machine learning deployment.

The project compares multiple machine learning algorithms and implements two ensemble models. An interactive Streamlit dashboard allows users to screen transactions, compare model performance, understand individual predictions and analyze the cost of incorrect classifications.

The application also incorporates automated testing, continuous integration, model integrity verification, input validation and centralized logging.

**Live Application:** https://fraudguard-ai-skr.streamlit.app

**GitHub Repository:** https://github.com/Sai7112/fraudguard-ai

---

## Problem Statement

Credit card fraud detection is a challenging machine learning problem because fraudulent transactions represent a very small proportion of overall financial transactions.

Traditional classification approaches that focus primarily on accuracy may perform poorly when detecting minority-class transactions.

An effective fraud detection system must balance:

- Detection of fraudulent transactions.
- Reduction of unnecessary fraud alerts.
- Minimization of missed fraudulent transactions.
- Interpretability of model predictions.
- Computational efficiency.
- Reliability of the screening application.

FraudGuard AI addresses these challenges through ensemble learning, imbalanced classification techniques, probability calibration, validation-based threshold selection and explainable AI.

## Project Objectives

- Develop machine learning models for credit card fraud detection.
- Address highly imbalanced transaction data.
- Compare multiple classification algorithms.
- Improve precision and F1-score through ensemble learning.
- Reduce unnecessary false-positive alerts.
- Analyze the trade-off between false positives and false negatives.
- Explain individual model predictions using SHAP.
- Develop an interactive transaction screening application.
- Implement automated software testing and continuous integration.
- Deploy the application through Streamlit Community Cloud.

---

## Key Features

- Two independently trained ensemble model versions.
- Single transaction screening.
- Batch CSV transaction screening.
- Built-in synthetic demonstration dataset.
- Adjustable fraud detection threshold.
- Transaction-level fraud scores.
- Review and Not flagged screening decisions.
- Relative transaction priority classification.
- Interactive model performance comparison.
- Precision-recall and ROC curve visualization.
- Confusion matrix analysis.
- False-positive and false-negative cost analysis.
- Global permutation feature importance.
- Local SHAP waterfall explanations.
- Automatically loaded synthetic SHAP reference dataset.
- Optional custom SHAP reference CSV upload.
- Dataset statistics and feature summaries.
- Transaction search and decision filtering.
- Downloadable prediction results.
- Input validation and error handling.
- Centralized application logging.
- SHA-256 model integrity verification.
- Automated unit, integration and application testing.
- GitHub Actions continuous integration.
- Cloud deployment through Streamlit.

---

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python 3.11 |
| Machine Learning | Scikit-learn, XGBoost, LightGBM |
| Ensemble Learning | Soft Voting, Weighted Voting |
| Imbalanced Learning | SMOTE, Class Weighting |
| Hyperparameter Selection | Grid Search, Cross-Validation |
| Probability Calibration | Sigmoid Calibration |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib |
| Explainable AI | SHAP, Permutation Importance |
| Web Application | Streamlit |
| Model Serialization | Joblib |
| Automated Testing | Pytest |
| Code Coverage | Pytest-cov |
| Logging | Python Logging |
| Model Integrity | SHA-256 |
| Version Control | Git, GitHub |
| Continuous Integration | GitHub Actions |
| Deployment | Streamlit Community Cloud |
| Development Environment | Visual Studio Code |

---

## Dataset

The project uses the Credit Card Fraud Detection dataset provided by the Machine Learning Group at Université Libre de Bruxelles (ULB) in collaboration with Worldline.

The dataset contains anonymized credit card transactions collected over two days in September 2013.

### Dataset Characteristics

| Description | Value |
|---|---:|
| Total transactions | 284,807 |
| Legitimate transactions | 284,315 |
| Fraudulent transactions | 492 |
| Fraud percentage | 0.1727% |
| Duplicate records removed | 1,081 |
| Records after preprocessing | 283,726 |
| Input features | 30 |
| Target variable | Class |
| Classification type | Binary classification |

### Input Features

The dataset contains:

- Time — elapsed time in seconds relative to the first transaction.
- Amount — transaction amount.
- V1–V28 — anonymized numerical features obtained through PCA.
- Class — target variable.

The target variable is represented as:

- Class 0: Legitimate transaction.
- Class 1: Fraudulent transaction.

The original meanings of the PCA-transformed features are unavailable because of confidentiality requirements.

### Dataset Source

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

The original training dataset is not included in this repository.

---

## System Architecture

```text
                 Credit Card Dataset
                         |
                         v
                  Data Preprocessing
                         |
                         v
                 Stratified Data Split
                         |
          +--------------+--------------+
          |              |              |
          v              v              v
      Training       Validation       Testing
          |              |              |
          v              |              |
      Model Training     |              |
          |              |              |
          v              v              |
     Hyperparameter Selection           |
          |                             |
          v                             |
      Ensemble Learning                 |
          |                             |
    +-----+----------------+            |
    |                      |            |
    v                      v            |
 V2 Baseline          V3 Calibrated     |
 Soft Voting          Weighted Voting   |
    |                      |            |
    +----------+-----------+            |
               |                        |
               v                        |
       Threshold Optimization           |
               |                        |
               v                        v
            Model Evaluation and Comparison
                         |
                         v
                 Model Serialization
                         |
                         v
                 Streamlit Dashboard
                         |
        +----------------+----------------+
        |                |                |
        v                v                v
     Fraud            Model            SHAP
   Screening         Analysis       Explainability
        |                |                |
        +----------------+----------------+
                         |
                         v
                  Human Review Support
```

### Application Processing Pipeline

```text
Synthetic Demo / Uploaded CSV / Manual Input
                       |
                       v
              Input Feature Validation
                       |
                       v
                Selected ML Model
                       |
                       v
                  Fraud Score
                       |
                       v
               Threshold Comparison
                       |
              +--------+--------+
              |                 |
              v                 v
           Review           Not flagged
              |                 |
              +--------+--------+
                       |
                       v
              Priority Classification
                       |
                       v
          Visualization and CSV Export
```

---

## Methodology

The dataset is highly imbalanced, making classification accuracy alone an unsuitable measure of fraud detection performance.

The project focuses on average precision, precision, recall, F1-score, ROC-AUC and classification cost.

The main implementation stages are:

1. Load the original dataset.
2. Perform exploratory data analysis.
3. Remove duplicate transactions.
4. Separate input features and target labels.
5. Perform stratified training, validation and test splitting.
6. Train multiple classification algorithms.
7. Apply relevant imbalance-handling techniques.
8. Compare baseline model performance.
9. Perform hyperparameter selection.
10. Construct ensemble models.
11. Apply probability calibration to V3.
12. Select classification thresholds using validation data.
13. Evaluate the models on the historical test dataset.
14. Save trained model artifacts and evaluation reports.
15. Integrate the models into a Streamlit dashboard.
16. Implement explainability and cost analysis.
17. Perform automated software testing.
18. Configure continuous integration and cloud deployment.

### Dataset Split

| Dataset | Percentage | Records |
|---|---:|---:|
| Training | 60% | 170,235 |
| Validation | 20% | 56,745 |
| Testing | 20% | 56,746 |
| Total | 100% | 283,726 |

Stratified sampling is used to preserve the minority-class distribution across the dataset splits.

Feature scaling and SMOTE are applied within the relevant training pipelines to reduce the risk of information leakage.

---

## Machine Learning Models

### V2 — Baseline Ensemble

The baseline experimentation evaluates the following algorithms:

- Logistic Regression.
- Logistic Regression with SMOTE.
- Random Forest.
- XGBoost.
- LightGBM.
- Soft Voting Ensemble.

### Baseline Validation Results

| Model | Validation Average Precision |
|---|---:|
| Soft Voting Ensemble | 0.8800 |
| Random Forest | 0.8782 |
| XGBoost | 0.8780 |
| LightGBM | 0.8593 |
| Logistic Regression with SMOTE | 0.7992 |
| Logistic Regression | 0.7876 |

The soft-voting ensemble achieved the highest validation average precision and was selected as the V2 baseline model.

### Soft Voting

Soft voting combines the predicted class probabilities of individual classifiers.

```text
Final Score = Average of Individual Model Probabilities
```

The final screening decision is obtained by comparing the ensemble score with the validation-selected classification threshold.

### V3 — Calibrated Weighted Ensemble

The V3 model was developed to improve the balance between fraud detection and unnecessary alerts.

It combines:

- Random Forest.
- XGBoost.
- LightGBM.

The main improvements include:

- Five-fold cross-validation.
- Hyperparameter selection.
- Weighted probability voting.
- Sigmoid probability calibration.
- Validation-based threshold selection.
- Improved precision.
- Reduced false-positive alerts.

### Selected Hyperparameters

| Model | Selected Hyperparameters |
|---|---|
| Random Forest | n_estimators=120, max_depth=16, min_samples_leaf=2 |
| XGBoost | n_estimators=120, max_depth=4, learning_rate=0.1 |
| LightGBM | n_estimators=120, num_leaves=31, learning_rate=0.1 |

### Weighted Voting

```text
                  w1P1 + w2P2 + w3P3
Ensemble Score = ---------------------
                       w1 + w2 + w3
```

Where:

- P1, P2 and P3 are individual classifier probability estimates.
- w1, w2 and w3 are the corresponding model weights.

### Probability Calibration

Sigmoid calibration is applied in V3 to improve the relationship between predicted scores and observed class frequencies.

Calibration does not guarantee reliable probability estimates under unseen or changing real-world transaction distributions.

---

## Model Performance

Both models were evaluated using the same historical test dataset containing 56,746 transactions.

### Performance Comparison

| Evaluation Metric | V2 Baseline | V3 Calibrated |
|---|---:|---:|
| Average Precision | **81.67%** | 81.15% |
| ROC-AUC | **97.03%** | 96.39% |
| Precision | 75.25% | **89.02%** |
| Recall | **80.00%** | 76.84% |
| F1-score | 77.55% | **82.49%** |
| Classification Threshold | 0.238002 | 0.084112 |
| Brier Score | Not reported | 0.000496 |

### Confusion Matrix

| Classification | V2 Baseline | V3 Calibrated |
|---|---:|---:|
| True Negatives | 56,626 | 56,642 |
| False Positives | 25 | 9 |
| False Negatives | 19 | 22 |
| True Positives | 76 | 73 |

### V2 Confusion Matrix

```text
                 Predicted
                Normal  Fraud

Actual Normal   56626     25
Actual Fraud       19     76
```

### V3 Confusion Matrix

```text
                 Predicted
                Normal  Fraud

Actual Normal   56642      9
Actual Fraud       22     73
```

### Key Findings

- V3 improved precision from 75.25% to 89.02%.
- V3 improved F1-score from 77.55% to 82.49%.
- V3 reduced false positives from 25 to 9.
- False-positive alerts were reduced by 64%.
- V2 achieved higher recall, average precision and ROC-AUC.
- V2 detected three additional fraudulent transactions on the historical test split.
- Model selection depends on the relative importance of false positives and false negatives.

Neither model is universally superior. V3 is preferable when reducing unnecessary alerts is important, while V2 offers higher recall at its saved threshold.

Both models were evaluated on the same previously examined test split. Therefore, the comparison is descriptive and does not represent independent external validation.

### Precision-Recall Curves

| V2 Baseline | V3 Calibrated |
|---|---|
| ![V2 PR Curve](reports/pr_curve.png) | ![V3 PR Curve](reports_v3/pr_curve.png) |

### ROC Curves

| V2 Baseline | V3 Calibrated |
|---|---|
| ![V2 ROC Curve](reports/roc_curve.png) | ![V3 ROC Curve](reports_v3/roc_curve.png) |

---

## Evaluation Metrics

### Precision

```text
Precision = TP / (TP + FP)
```

Precision measures the proportion of flagged transactions that are actually fraudulent.

### Recall

```text
Recall = TP / (TP + FN)
```

Recall measures the proportion of actual fraudulent transactions successfully detected.

### F1-score

```text
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```

F1-score provides a balance between precision and recall.

### Average Precision

Average precision summarizes precision-recall performance across different classification thresholds.

It is particularly useful for evaluating highly imbalanced classification problems.

### ROC-AUC

ROC-AUC measures the ability of a classifier to distinguish between positive and negative classes across classification thresholds.

### Brier Score

```text
Brier Score = (1/N) × Σ(Predicted Probability - Actual Label)²
```

The Brier score measures the squared error of probability predictions.

A lower Brier score indicates lower probability prediction error, although it should be interpreted in the context of class imbalance.

---

## Threshold Optimization

Traditional binary classifiers commonly use a default classification threshold of 0.5.

However, this threshold may not be suitable for highly imbalanced fraud detection problems.

FraudGuard AI uses thresholds selected using validation data.

| Model | Saved Threshold |
|---|---:|
| V2 Baseline | 0.238002 |
| V3 Calibrated | 0.084112 |

The screening decision is determined as follows:

```text
If Fraud Score >= Threshold:
    Review

Otherwise:
    Not flagged
```

Users can also adjust the threshold through the interactive dashboard.

### Priority Classification

| Condition | Priority |
|---|---|
| Score ≥ Threshold | High |
| Threshold / 2 ≤ Score < Threshold | Elevated |
| Score < Threshold / 2 | Low |

These priority levels are relative screening categories rather than independently validated financial risk classifications.

---

## Cost-Sensitive Analysis

Fraud detection involves different consequences for false-positive and false-negative classifications.

A false positive may result in unnecessary transaction review, while a false negative may allow a fraudulent transaction to remain undetected.

FraudGuard AI allows users to analyze these trade-offs by assigning different classification costs.

### Cost Function

```text
Total Cost = (FP × FP Cost) + (FN × FN Cost)
```

### Example 1

Assume:

- False-positive cost = 1 unit.
- False-negative cost = 10 units.

| Model | Calculation | Total Cost |
|---|---|---:|
| V2 | (25 × 1) + (19 × 10) | 215 |
| V3 | (9 × 1) + (22 × 10) | 229 |

### Example 2

Assume:

- False-positive cost = 2 units.
- False-negative cost = 5 units.

| Model | Calculation | Total Cost |
|---|---|---:|
| V2 | (25 × 2) + (19 × 5) | 145 |
| V3 | (9 × 2) + (22 × 5) | 128 |

### Break-Even Cost Ratio

```text
25 × FP Cost + 19 × FN Cost
=
9 × FP Cost + 22 × FN Cost

16 × FP Cost = 3 × FN Cost

FN Cost / FP Cost = 16 / 3

Break-Even Ratio ≈ 5.33
```

At the saved classification thresholds:

- V3 has a lower illustrative cost when the FN-to-FP cost ratio is below 5.33.
- V2 has a lower illustrative cost when the ratio is above 5.33.

These costs are illustrative and do not represent actual banking losses.

The application does not automatically re-optimize classification thresholds when cost values change.

---

## Explainable Artificial Intelligence

FraudGuard AI integrates two explainability techniques to improve understanding of model behavior.

### Global Permutation Importance

Permutation importance evaluates how model performance changes when individual feature values are randomly shuffled.

The dashboard displays global permutation importance calculated for the V3 model using a validation subset.

This helps identify features that contribute to model performance.

Global permutation importance is not the same as global SHAP importance.

### Local SHAP Explainability

SHAP stands for SHapley Additive exPlanations.

It provides feature-level contributions for individual model predictions.

FraudGuard AI uses approximate permutation SHAP to explain the fraud score generated for a selected transaction.

```text
Predicted Score = Expected Score + Sum of SHAP Contributions
```

The waterfall chart displays:

- Expected model output.
- Individual feature contributions.
- Features that increase the predicted fraud score.
- Features that decrease the predicted fraud score.
- Final predicted fraud score.

Both V2 and V3 support local SHAP explanations.

### Synthetic SHAP Reference Dataset

The application includes an independently generated synthetic reference dataset.

| Property | Value |
|---|---|
| File | reports_v3/synthetic_shap_reference.csv |
| Number of transactions | 100 |
| Number of features | 30 |
| Random seed | 123 |
| Original customer records | None |
| Background rows used per explanation | Up to 15 |
| Explanation algorithm | Permutation SHAP |

Users can generate SHAP explanations without uploading a reference dataset.

The application also supports uploading a custom reference CSV.

### Explainability Limitations

The synthetic reference dataset is not a statistically validated representation of real banking transactions.

SHAP explanations depend on the selected reference distribution and should not be interpreted as causal relationships or proof of fraud.

The original financial meanings of the PCA-transformed features are unavailable.

---

## Synthetic Demonstration Dataset

FraudGuard AI includes a synthetic dataset that allows visitors to explore the application without downloading or uploading the original training dataset.

### Dataset Properties

| Property | Value |
|---|---|
| File | synthetic_demo.csv |
| Number of transactions | 100 |
| Number of features | 30 |
| Random seed | 42 |
| Artificial anomaly patterns | Included |
| Original customer records | None |
| Ground-truth fraud labels | Not provided |

The synthetic data generator creates:

- Numerical PCA-like features.
- Artificial transaction times.
- Positive transaction amounts.
- Selected artificial anomaly patterns.

### Demonstration Results

At the saved model thresholds, local demonstration testing produced the following screening results:

| Model | Transactions | Review | Not flagged |
|---|---:|---:|---:|
| V2 Baseline | 100 | 10 | 90 |
| V3 Calibrated | 100 | 5 | 95 |

These results demonstrate application functionality.

They must not be interpreted as model accuracy, precision, recall or real-world fraud detection performance because the synthetic dataset does not contain validated fraud labels.

---

## Application Dashboard

The Streamlit application contains seven interactive sections.

### 1. Overview

Displays:

- Active machine learning model.
- Average precision.
- ROC-AUC.
- Precision.
- Recall.
- F1-score.
- Saved classification threshold.
- Model-related limitations.

### 2. Screen Transactions

Supports three input methods:

- Synthetic Demo.
- Upload CSV.
- Single transaction.

Users can:

- Download a CSV template.
- Adjust the review threshold.
- Screen multiple transactions.
- Enter individual transaction features.
- View transaction-level fraud scores.
- View review and not flagged counts.
- Analyze fraud score distributions.
- Filter transactions by screening decision.
- Search transaction identifiers.
- Export prediction results.

The exported prediction CSV contains:

| Column | Description |
|---|---|
| transaction_id | Sequential transaction identifier |
| fraud_score | Predicted model score |
| decision | Review or Not flagged |
| priority | High, Elevated or Low |

### 3. Model Comparison

Displays:

- V2 and V3 evaluation metrics.
- Historical confusion matrices.
- Normalized confusion matrices.
- Precision-recall curves.
- ROC curves.
- Validation performance.
- Cross-validation results where available.

### 4. Cost Analysis

Provides:

- Adjustable false-positive cost.
- Adjustable false-negative cost.
- Total classification cost comparison.
- Cost sensitivity visualization.
- Break-even cost ratio.

### 5. Explainability

Provides:

- Global permutation feature importance.
- Local SHAP explanations.
- Transaction selection.
- Automatic synthetic reference loading.
- Optional reference CSV upload.
- Interactive SHAP waterfall chart generation.

### 6. Data Analytics

Displays:

- Original dataset size.
- Duplicate records removed.
- Training fraud percentage.
- Class distribution.
- Feature summary statistics.

![Class Distribution](reports_v3/class_distribution.png)

### 7. About

Provides information about the application, methodology, intended usage and limitations.

---

## Project Structure

```text
fraudguard-ai/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── data/
│   └── .gitkeep
│
├── models/
│   ├── .gitkeep
│   └── fraud.joblib
│
├── models_v3/
│   └── fraud.joblib
│
├── reports/
│   ├── .gitkeep
│   ├── test_metrics.json
│   ├── validation_comparison.csv
│   ├── pr_curve.png
│   └── roc_curve.png
│
├── reports_v3/
│   ├── test_metrics.json
│   ├── cv_comparison.csv
│   ├── validation_comparison.csv
│   ├── global_importance.csv
│   ├── class_counts.csv
│   ├── class_distribution.png
│   ├── eda.json
│   ├── feature_summary.csv
│   ├── pr_curve.png
│   ├── roc_curve.png
│   └── synthetic_shap_reference.csv
│
├── tests/
│   ├── test_fraud_core.py
│   ├── test_model_integration.py
│   ├── test_streamlit_app.py
│   └── test_threshold.py
│
├── app.py
├── app_v4.py
├── train.py
├── train_v3.py
├── fraud_core.py
├── logger_config.py
├── generate_demo.py
├── generate_shap_reference.py
├── generate_roc.py
├── sample.py
├── synthetic_demo.csv
├── model_checksums.sha256
├── requirements.txt
├── DATA_LICENSE.md
├── .gitignore
└── README.md
```

### Important Source Files

| File | Description |
|---|---|
| app.py | Original baseline Streamlit application |
| app_v4.py | Main interactive dashboard |
| train.py | V2 model training and evaluation |
| train_v3.py | V3 ensemble training and calibration |
| fraud_core.py | Input validation, screening decisions and cost calculations |
| logger_config.py | Centralized application logging |
| generate_demo.py | Synthetic demonstration dataset generation |
| generate_shap_reference.py | Synthetic SHAP reference generation |
| generate_roc.py | V2 ROC curve generation |
| sample.py | Original dataset-based local sampling utility |
| model_checksums.sha256 | Model integrity verification |
| requirements.txt | Python dependency versions |
| ci.yml | Automated GitHub Actions workflow |

---

## Model and Data Availability

The repository includes:

- Application source code.
- Model training scripts.
- Trained V2 and V3 model artifacts.
- Historical evaluation reports.
- Synthetic demonstration transactions.
- Synthetic SHAP reference transactions.
- Automated tests.
- Continuous integration configuration.
- Model integrity checksums.

The following original dataset-related files are not distributed:

| File | Purpose |
|---|---|
| data/creditcard.csv | Original training dataset |
| sample_transactions.csv | Original dataset-derived demonstration transactions |
| reports_v3/shap_reference.csv | Original dataset-derived SHAP reference |

The included trained models and synthetic datasets allow the main application to run without downloading the original training dataset or retraining the models.

The original dataset is required only when reproducing the training experiments or using the original sampling utility.

---

## Installation and Setup

### Prerequisites

- Python 3.11.
- Git.
- Internet connection for installing dependencies.
- Sufficient memory and storage for optional model training.

### Step 1 — Clone the Repository

```bash
git clone https://github.com/Sai7112/fraudguard-ai.git
cd fraudguard-ai
```

### Step 2 — Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 3 — Activate the Virtual Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Windows Command Prompt:

```cmd
.venv\Scripts\activate.bat
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### Step 4 — Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Step 5 — Verify Dependencies

```bash
python -m pip check
```

### Step 6 — Run the Application

```bash
python -m streamlit run app_v4.py
```

Open the local address displayed in the terminal.

```text
http://localhost:8501
```

No model retraining is required to run the main application using the included artifacts.

---

## Cloud Deployment

FraudGuard AI is deployed using Streamlit Community Cloud.

### Deployment Configuration

| Parameter | Configuration |
|---|---|
| Hosting Platform | Streamlit Community Cloud |
| Repository | Sai7112/fraudguard-ai |
| Branch | main |
| Main Application File | app_v4.py |
| Development Python Version | 3.11 |
| Dependency Configuration | requirements.txt |

### Live Application

https://fraudguard-ai-skr.streamlit.app

The application is designed to load the included model artifacts, evaluation reports, synthetic demonstration dataset and synthetic SHAP reference dataset directly from the repository.

The original training dataset is not required for cloud inference.

---

## Reproducing Model Training

Model training is optional because trained model artifacts are already included.

To reproduce the training experiments, download the original Credit Card Fraud Detection dataset from Kaggle.

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Extract the dataset and place the CSV file in the following location:

```text
data/
└── creditcard.csv
```

### Train V2 Baseline Model

```bash
python train.py --data data/creditcard.csv
```

### Train V3 Calibrated Ensemble

```bash
python train_v3.py --data data/creditcard.csv
```

Refer to the training scripts for available arguments and configuration options.

### Generate Synthetic Demonstration Data

```bash
python generate_demo.py
```

Generated file:

```text
synthetic_demo.csv
```

### Generate Synthetic SHAP Reference Data

```bash
python generate_shap_reference.py
```

Generated file:

```text
reports_v3/synthetic_shap_reference.csv
```

### Generate V2 ROC Curve

```bash
python generate_roc.py
```

The ROC generation utility requires the relevant trained model and evaluation data.

Retraining may produce different numerical results and model checksums depending on the execution environment.

---

## Automated Testing

FraudGuard AI includes automated tests covering core functionality, trained model integration, threshold optimization and Streamlit application behavior.

### Testing Summary

| Test Category | Number of Tests | Status |
|---|---:|---|
| Core functionality | 34 | Passed |
| Model integration | 24 | Passed |
| Streamlit application | 24 | Passed |
| Threshold optimization | 1 | Passed |
| Total | **83** | **Passed** |

### Core Functionality Testing

The core tests verify:

- DataFrame input validation.
- Required feature validation.
- Missing column handling.
- Duplicate column handling.
- Invalid numerical input handling.
- Empty input handling.
- Infinite and missing values.
- Invalid classification thresholds.
- Threshold boundary conditions.
- Fraud score validation.
- Screening decisions.
- Priority classification.
- Confusion matrix validation.
- Cost calculation.

Run the core tests:

```bash
python -m pytest tests/test_fraud_core.py -v
```

### Model Integration Testing

The integration tests verify both V2 and V3 models.

The tests cover:

- Model artifact loading.
- Model bundle structure.
- Prediction method availability.
- Saved classification thresholds.
- Feature compatibility.
- Input preparation.
- Batch prediction dimensions.
- Fraud score ranges.
- Finite predictions.
- Prediction consistency.
- Single transaction prediction.
- End-to-end screening.

Run the integration tests:

```bash
python -m pytest tests/test_model_integration.py -v
```

### Streamlit Application Testing

The application tests verify:

- Dashboard initialization.
- V2 and V3 model selection.
- Historical evaluation metric display.
- Navigation across all seven pages.
- Synthetic transaction screening.
- Direct model prediction comparison.
- Transaction identifier uniqueness.
- Screening decision consistency.
- Priority classification.
- Review filtering.
- Not flagged filtering.
- Transaction search.
- Minimum and maximum thresholds.
- Single transaction screening.
- Model comparison.
- Cost analysis.
- Explainability page availability.
- Dataset analytics.
- About page.

Run the application tests:

```bash
python -m pytest tests/test_streamlit_app.py -v
```

### Threshold Testing

```bash
python -m pytest tests/test_threshold.py -v
```

### Run the Complete Test Suite

```bash
python -m pytest tests/ -v
```

### Code Coverage

```bash
python -m pytest tests/ -v --cov=fraud_core --cov-branch --cov-report=term-missing
```

### Latest Verified Local Results

| Parameter | Result |
|---|---:|
| Total tests | 83 |
| Passed tests | 83 |
| Failed tests | 0 |
| Errors | 0 |
| Core statements | 57 |
| Statements covered | 57 |
| Missing statements | 0 |
| Core branches | 34 |
| Branches covered | 34 |
| Statement coverage | 100% |
| Branch coverage | 100% |
| Latest local execution time | 43.85 seconds |

### Generate HTML Coverage Report

```bash
python -m pytest tests/ --cov=fraud_core --cov-branch --cov-report=html
```

Open:

```text
htmlcov/index.html
```

The reported 100% coverage applies specifically to `fraud_core.py`, not the entire project.

SHAP waterfall generation has also been manually verified locally for both model versions. The automated explainability page test checks page availability rather than executing the full SHAP computation.

Automated software testing verifies application functionality and does not establish real-world model accuracy.

---

## Continuous Integration

FraudGuard AI uses GitHub Actions to automate software quality checks.

The workflow runs automatically when changes are pushed to the main branch or when pull requests target the main branch.

Manual workflow execution is also supported.

### CI Pipeline

```text
GitHub Push / Pull Request
             |
             v
      Repository Checkout
             |
             v
       Python 3.11 Setup
             |
             v
      Install Dependencies
             |
             v
      Dependency Validation
             |
             v
      Required File Checks
             |
             v
    SHA-256 Model Verification
             |
             v
       Python Syntax Check
             |
             v
     Complete Automated Tests
             |
             v
      Core Coverage Analysis
             |
             v
       Upload Test Reports
```

### CI Configuration

| Parameter | Configuration |
|---|---|
| Runner | Ubuntu Latest |
| Python Version | 3.11 |
| Repository Checkout | actions/checkout@v6 |
| Testing Framework | Pytest |
| Configured Automated Tests | 83 |
| Minimum Core Coverage | 98% |
| Statement Coverage | Enabled |
| Branch Coverage | Enabled |
| Model Integrity Verification | Enabled |
| Test Report Upload | Enabled |
| Latest Full Workflow Status | Passed |

### Generated CI Artifacts

- XML coverage report.
- HTML coverage report.
- JUnit test results.

Workflow configuration:

```text
.github/workflows/ci.yml
```

GitHub Actions:

https://github.com/Sai7112/fraudguard-ai/actions

---

## Application Logging

FraudGuard AI implements centralized logging using Python's built-in logging module.

The logging system records:

- Model loading events.
- Successful model loading.
- Model loading failures.
- Successful screening operations.
- Active model version.
- Number of screened transactions.
- Model inference execution time.
- Screening errors and exception types.

### Example Log Output

```text
INFO | fraudguard | Loading model from models

INFO | fraudguard | Model loaded successfully

INFO | fraudguard | Screening completed |
Model=V2 Baseline |
Transactions=100 |
Inference=0.0400s
```

The values above are illustrative log entries.

### Log Rotation

| Parameter | Configuration |
|---|---|
| Logging Level | INFO |
| Maximum Log File Size | 1 MB |
| Backup Files | 3 |
| File Encoding | UTF-8 |
| Console Logging | Enabled |
| File Logging | Enabled when available |

Log file location:

```text
logs/fraudguard.log
```

Individual transaction feature values are not recorded by the screening logger.

Generated log files are excluded from version control.

The logging system supports application debugging and basic operational visibility but is not a complete production monitoring solution.

---

## Model Integrity Verification

SHA-256 checksums are used to verify the integrity of the distributed model artifacts.

The checksum configuration is stored in:

```text
model_checksums.sha256
```

### Verify Models on Windows

```powershell
Get-FileHash .\models\fraud.joblib -Algorithm SHA256

Get-FileHash .\models_v3\fraud.joblib -Algorithm SHA256
```

Compare the generated hashes with the values recorded in `model_checksums.sha256`.

### Verify Models on Linux

```bash
sha256sum --check model_checksums.sha256
```

The GitHub Actions workflow automatically verifies the model checksums before running the test suite.

Newly trained models may produce different checksums and require updated integrity records.

Only trusted Joblib artifacts should be loaded because serialized Python objects can execute code during deserialization.

---

## Reproducibility

The project incorporates several measures to improve reproducibility:

- Fixed random seeds where applicable.
- Stratified dataset splitting.
- Separate training, validation and test datasets.
- Explicit Python dependency versions.
- Documented model training procedures.
- Saved evaluation reports.
- Reproducible synthetic data generation.
- Model integrity checksums.
- Automated software testing.
- Git-based version control.
- GitHub Actions continuous integration.

An earlier complete local project version was also verified in a newly created Windows virtual environment.

Exact numerical reproducibility across different operating systems, hardware and library environments is not guaranteed.

---

## Engineering Highlights

FraudGuard AI demonstrates the integration of machine learning experimentation with software engineering practices.

The project includes:

- End-to-end machine learning development.
- Imbalanced classification.
- Ensemble model comparison.
- Probability calibration.
- Validation-based threshold selection.
- Explainable artificial intelligence.
- Cost-sensitive decision analysis.
- Modular core application logic.
- Defensive input validation.
- Automated unit and integration testing.
- Automated application testing.
- Statement and branch coverage measurement.
- Centralized logging.
- Model artifact integrity verification.
- Continuous integration.
- Interactive cloud deployment.
- Technical documentation.

---

## Limitations

- The dataset contains historical transactions collected in 2013.
- The dataset is highly imbalanced.
- Most input features are anonymized PCA components.
- The models have not been independently validated using external banking datasets.
- Both model versions were evaluated on the same previously examined test split.
- Probability calibration may not generalize to changing transaction distributions.
- Synthetic demonstration transactions do not contain validated fraud labels.
- Synthetic data does not establish real-world model accuracy.
- The synthetic SHAP reference is not representative of actual banking transactions.
- SHAP explanations are approximate and reference-dependent.
- Feature importance does not establish causality.
- Priority levels are relative to the selected threshold.
- Cost analysis uses illustrative values rather than actual financial losses.
- The application does not automatically optimize thresholds for changing costs.
- The application does not include real-time banking integration.
- Production-grade authentication, monitoring and security controls are not implemented.
- The project is intended for educational, research and portfolio purposes.

---

## Future Improvements

Potential future improvements include:

- Independent external dataset validation.
- Temporal validation using more recent transactions.
- Automated cost-sensitive threshold optimization.
- Data drift detection.
- Concept drift detection.
- Real-time transaction screening.
- FastAPI-based model serving.
- Docker-based deployment.
- MLflow experiment tracking.
- Model registry integration.
- Automated model retraining.
- Production-oriented monitoring and alerting.
- Secure authentication.
- Role-based access control.
- Database integration.
- Additional probability calibration methods.
- Evaluation of representative SHAP reference distributions.
- Large-scale transaction processing.

These improvements represent possible future extensions rather than functionality currently implemented.

---

## Dataset Attribution and Licensing

The original Credit Card Fraud Detection dataset is provided by the Machine Learning Group at Université Libre de Bruxelles (ULB) in collaboration with Worldline.

The original training dataset and original dataset-derived demonstration transaction files are not included in this repository.

The included synthetic demonstration and synthetic SHAP reference datasets are generated programmatically.

Users should obtain the original dataset from its official distribution page and comply with the applicable dataset license and usage conditions.

Dataset source:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Additional attribution and licensing information is available in:

```text
DATA_LICENSE.md
```

### Research Reference

Dal Pozzolo, A., Caelen, O., Johnson, R. A., and Bontempi, G. (2015). Calibrating Probability with Undersampling for Unbalanced Classification. IEEE Symposium Series on Computational Intelligence.

---

## Disclaimer

FraudGuard AI is a machine learning portfolio project developed for educational and research purposes.

A transaction marked for review is not necessarily fraudulent, and a transaction that is not flagged is not necessarily legitimate.

The application should not be used as the sole basis for financial decisions, transaction blocking or real-world fraud investigations.

The synthetic demonstration dataset and synthetic SHAP reference dataset are intended to demonstrate software functionality and model behavior.

Do not upload sensitive financial information, actual card numbers or personally identifiable information.

---

## Author

**S V Sai Krishna Reddy**


GitHub: https://github.com/Sai7112

Live Project: https://fraudguard-ai-skr.streamlit.app

---

**FraudGuard AI — An end-to-end machine learning project combining fraud detection, explainability, cost-sensitive analysis, automated testing and cloud deployment.**