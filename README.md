# FraudGuard AI — Credit Card Fraud Detection

FraudGuard AI is a machine learning project for detecting potentially fraudulent credit card transactions. I developed this project to explore imbalanced classification, ensemble learning, model calibration, explainable AI and the deployment of machine learning models through a web application.

The project compares different machine learning algorithms and implements two ensemble models. An interactive Streamlit dashboard allows users to screen transactions, compare model performance, understand predictions and analyze the cost of incorrect classifications.

## Features

- Single transaction and batch CSV screening.
- Baseline and calibrated ensemble models.
- Adjustable fraud detection threshold.
- Interactive model performance comparison.
- Local SHAP explanations.
- Global feature importance analysis.
- False-positive and false-negative cost analysis.
- Dataset statistics and visualization.
- Downloadable prediction results.
- Input validation and error handling.
- Centralized application logging with log rotation.
- Automated unit, integration and application testing.
- GitHub Actions continuous integration workflow.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python 3.11 |
| Machine Learning | Scikit-learn, XGBoost, LightGBM |
| Imbalanced Learning | SMOTE, class weighting |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib |
| Explainability | SHAP, permutation importance |
| Web Application | Streamlit |
| Model Serialization | Joblib |
| Testing | Pytest, Pytest-cov |
| Logging | Python Logging |
| Version Control | Git, GitHub |
| Continuous Integration | GitHub Actions |

## Dataset

The project uses the Credit Card Fraud Detection dataset provided by the Machine Learning Group at Université Libre de Bruxelles (ULB) in collaboration with Worldline.

The dataset contains anonymized credit card transactions collected over two days in September 2013.

| Description | Value |
|---|---:|
| Total transactions | 284,807 |
| Legitimate transactions | 284,315 |
| Fraudulent transactions | 492 |
| Fraud percentage | 0.1727% |
| Duplicate records removed | 1,081 |
| Records after preprocessing | 283,726 |
| Input features | 30 |

The input features include Time, Amount and 28 anonymized PCA features (V1–V28). The target variable, Class, indicates whether a transaction is legitimate (0) or fraudulent (1).

Dataset: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

## Methodology

The dataset is highly imbalanced, so accuracy alone is not a suitable measure of model performance. The project focuses on average precision, precision, recall, F1-score and ROC-AUC.

The main steps are:

1. Load and clean the dataset.
2. Remove duplicate transactions.
3. Separate features and target labels.
4. Split the dataset using stratified sampling.
5. Train and compare machine learning models.
6. Perform hyperparameter selection for the calibrated ensemble.
7. Select models using validation performance.
8. Determine the classification threshold using validation data.
9. Evaluate the models on the test dataset.
10. Save trained models and evaluation reports locally.
11. Integrate the models into a Streamlit application.
12. Validate application functionality through automated testing.

### System Architecture

```text
Credit Card Transaction Dataset
              |
              v
      Data Preprocessing
              |
              v
      Stratified Data Split
              |
              v
      Model Training and Evaluation
              |
       +------+------+
       |             |
       v             v
   V2 Baseline   V3 Calibrated
    Ensemble       Ensemble
       |             |
       +------+------+
              |
              v
       Model Serialization
              |
              v
       Streamlit Dashboard
              |
       +------+------+
       |      |      |
       v      v      v
   Fraud    Model   Explainable
 Screening Analysis     AI
              |
              v
      Human Review Decision
```

### Dataset Split

| Split | Percentage | Records |
|---|---:|---:|
| Training | 60% | 170,235 |
| Validation | 20% | 56,745 |
| Testing | 20% | 56,746 |

Feature scaling and SMOTE are applied within the relevant training pipelines to prevent information leakage between training and evaluation datasets.

## Models

### V2 — Baseline Model

The following algorithms were evaluated during baseline experimentation:

- Logistic Regression
- Logistic Regression with SMOTE
- Random Forest
- XGBoost
- LightGBM
- Soft Voting Ensemble

The soft-voting ensemble achieved the highest validation average precision and was selected as the baseline model.

### V3 — Calibrated Ensemble

The second model was developed to improve the balance between fraud detection and false alerts.

It combines Random Forest, XGBoost and LightGBM using weighted voting. Five-fold cross-validation is used for hyperparameter selection, and sigmoid calibration is applied to improve probability estimation.

The model also uses a validation-based classification threshold instead of relying on the default threshold of 0.5.

## Model Performance

Both models were evaluated on the same historical test dataset containing 56,746 transactions.

| Metric | V2 Baseline | V3 Calibrated |
|---|---:|---:|
| Average Precision | 81.67% | 81.15% |
| ROC-AUC | 97.03% | 96.39% |
| Precision | 75.25% | 89.02% |
| Recall | 80.00% | 76.84% |
| F1-score | 77.55% | 82.49% |
| Classification Threshold | 0.238002 | 0.084112 |
| Brier Score | — | 0.000496 |

### Confusion Matrix Results

| Classification | V2 | V3 |
|---|---:|---:|
| True Negatives | 56,626 | 56,642 |
| False Positives | 25 | 9 |
| False Negatives | 19 | 22 |
| True Positives | 76 | 73 |

The V3 model improved precision and F1-score while reducing false positives from 25 to 9, a reduction of 64%.

However, V2 achieved better recall, average precision and ROC-AUC. This shows that the preferred model depends on the importance of missed fraud cases compared with unnecessary transaction reviews.

Since both models were evaluated on the same previously examined test split, these results should be treated as a descriptive comparison rather than independent external validation.

### Key Findings

- V3 achieved a precision of 89.02%.
- V3 improved the F1-score from 77.55% to 82.49%.
- V3 reduced false positives by 64%.
- V2 detected more fraudulent transactions on the historical test split.
- Model selection depends on the operational cost of false positives and false negatives.
- Probability calibration does not guarantee reliable predictions on unseen real-world transaction distributions.

## Application

The Streamlit dashboard consists of seven sections.

### Overview

Displays the selected model, evaluation metrics and saved classification threshold.

### Screen Transactions

Supports CSV uploads, demonstration data and manual transaction entry.

Users can adjust the classification threshold, filter predictions and download screening results.

The application assigns transactions one of two screening decisions:

- Review
- Not flagged

Transactions are also assigned relative priority levels of High, Elevated or Low based on the selected threshold.

These decisions support human review and do not establish whether a transaction is genuinely fraudulent.

### Model Comparison

Compares V2 and V3 using evaluation metrics, confusion matrices, precision-recall curves and ROC curves.

### Cost Analysis

Allows users to assign different costs to false positives and false negatives.

The total classification cost is calculated as:

```text
Total Cost = (False Positives × FP Cost)
           + (False Negatives × FN Cost)
```

For example, when a false positive costs 1 unit and a false negative costs 10 units:

| Model | Total Cost |
|---|---:|
| V2 | 215 |
| V3 | 229 |

The break-even false-negative to false-positive cost ratio is approximately 5.33 at the saved model thresholds.

These are illustrative costs rather than actual financial losses. The cost analysis does not automatically re-optimize the classification threshold.

### Explainability

Uses permutation importance to understand the global feature importance of the V3 model and approximate SHAP explanations to examine individual predictions.

Since most dataset features are anonymized PCA components, their original financial meanings are unavailable.

### Data Analytics

Displays dataset statistics, class distribution, duplicate records and feature summaries.

### About

Provides information about the application, methodology and limitations.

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
│   └── .gitkeep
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
│   └── roc_curve.png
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
├── generate_roc.py
├── sample.py
├── model_checksums.sha256
├── requirements.txt
├── DATA_LICENSE.md
├── .gitignore
└── README.md
```

## Model and Data Availability

This repository contains the application source code, training scripts, automated tests, evaluation reports and continuous integration configuration.

The following files are generated or obtained locally and are not distributed with this repository:

| File | Purpose |
|---|---|
| `data/creditcard.csv` | Original training dataset |
| `models/fraud.joblib` | Trained V2 ensemble |
| `models_v3/fraud.joblib` | Trained V3 calibrated ensemble |
| `sample_transactions.csv` | Demonstration transactions |
| `reports_v3/shap_reference.csv` | Reference data for SHAP explanations |

These files are excluded from version control as a precaution regarding dataset and artifact redistribution.

Users must obtain the original dataset and generate the required artifacts locally before running the complete application.

The included evaluation reports describe the original local experiments. Results from newly trained models may differ depending on the execution environment and library versions.

## Installation

### 1. Prerequisites

- Python 3.11
- Git
- Internet connection for downloading dependencies and the dataset
- Sufficient memory and storage for model training

### 2. Clone the Repository

```bash
git clone https://github.com/Sai7112/fraudguard-ai.git
cd fraudguard-ai
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the virtual environment.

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

### 4. Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Verify dependency compatibility:

```bash
python -m pip check
```

### 5. Download the Dataset

Download the Credit Card Fraud Detection dataset from Kaggle:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Extract the dataset and place `creditcard.csv` inside the `data` directory.

```text
data/
└── creditcard.csv
```

## Model Training

### Train the V2 Baseline Model

```bash
python train.py --data data/creditcard.csv
```

### Train the V3 Calibrated Ensemble

```bash
python train_v3.py --data data/creditcard.csv
```

The training scripts generate the model artifacts and corresponding evaluation reports locally.

### Generate Demonstration Transactions

```bash
python sample.py
```

This generates a demonstration CSV containing 100 anonymized transactions.

The demonstration data is intended to showcase application functionality and should not be used as an independent test dataset because it may overlap with training data.

### Generate the V2 ROC Curve

```bash
python generate_roc.py
```

Run this script after training the V2 model.

## Running the Application

After generating the required model artifacts, launch the Streamlit dashboard:

```bash
python -m streamlit run app_v4.py
```

Open the local address displayed in the terminal, typically:

```text
http://localhost:8501
```

The application supports both the V2 baseline and V3 calibrated ensemble models.

The original basic application can also be launched using:

```bash
python -m streamlit run app.py
```

## Testing

The project includes automated tests for core functionality, model integration and Streamlit application behavior.

### Core and Threshold Testing

The core tests verify:

- Input feature validation.
- Missing and duplicate column handling.
- Invalid numerical input handling.
- Invalid DataFrame input handling.
- Classification threshold boundaries.
- Fraud screening decisions.
- Priority assignment.
- Confusion matrix validation.
- Classification cost calculation.

Run the core tests:

```bash
python -m pytest tests/test_fraud_core.py tests/test_threshold.py -v
```

### Model Integration Testing

The integration tests verify:

- Model artifact loading.
- Model bundle structure.
- Feature compatibility.
- Prediction output dimensions.
- Fraud score ranges.
- Prediction consistency.
- End-to-end transaction screening.

Run the integration tests after generating the required local artifacts:

```bash
python -m pytest tests/test_model_integration.py -v
```

### Streamlit Application Testing

The application tests verify:

- Dashboard initialization.
- Navigation between application sections.
- Model selection.
- Evaluation metric display.
- Demonstration transaction screening.
- Decision filtering.
- Threshold adjustment.
- Single transaction screening.
- Cost analysis.
- Explainability section availability.
- Dataset analytics.

Run the application tests:

```bash
python -m pytest tests/test_streamlit_app.py -v
```

### Complete Test Suite

After generating the required model and demonstration artifacts, run:

```bash
python -m pytest tests/ -v
```

### Code Coverage

Run core tests with statement and branch coverage:

```bash
python -m pytest tests/test_fraud_core.py tests/test_threshold.py --cov=fraud_core --cov-branch --cov-report=term-missing --cov-fail-under=98
```

Generate an HTML coverage report:

```bash
python -m pytest tests/test_fraud_core.py tests/test_threshold.py --cov=fraud_core --cov-branch --cov-report=html
```

The HTML coverage report is generated in:

```text
htmlcov/index.html
```

### Testing Achievements

| Parameter | Result |
|---|---|
| Previously verified complete local test suite | 83 passed |
| Previously verified core module coverage | 100% |
| Core and threshold tests configured for CI | 35 |
| Minimum CI coverage requirement | 98% |
| Testing framework | Pytest |
| Coverage measurement | Statement and branch coverage |
| Fresh Windows virtual environment verification | Completed |

The complete local test suite requires trained models and demonstration transaction data.

The repository CI workflow runs the core and threshold tests without requiring those excluded artifacts.

The reported 100% coverage applies to `fraud_core.py`, not the entire project.

## Continuous Integration

The project includes a GitHub Actions workflow configured to perform automated quality checks.

The workflow performs the following operations:

1. Checks out the repository.
2. Configures Python 3.11.
3. Installs system and Python dependencies.
4. Checks dependency compatibility.
5. Verifies Python syntax.
6. Executes core and threshold tests.
7. Measures statement and branch coverage.
8. Enforces a minimum coverage requirement of 98%.
9. Generates and uploads testing reports.

The workflow configuration is available in:

```text
.github/workflows/ci.yml
```

Local testing has been completed. Remote GitHub Actions execution must be verified after publication.

## Application Logging

FraudGuard AI uses Python's logging module to record application events.

The logging system records:

- Model loading events.
- Successful screening operations.
- Number of screened transactions.
- Model inference time.
- Screening errors and exception types.

A rotating file handler limits the size of individual log files and maintains backup logs.

Logs are generated locally in:

```text
logs/fraudguard.log
```

The logging system avoids recording individual transaction feature values.

Log files are excluded from version control.

## Model Integrity

SHA-256 checksums were generated for the original locally trained model artifacts to verify file integrity.

The recorded checksums are available in:

```text
model_checksums.sha256
```

These checksums correspond to the original model files and are retained for historical reference.

Newly trained model artifacts may have different checksums and should be verified using newly generated hashes.

Only trusted Joblib model artifacts should be loaded because serialized Python objects can execute code during deserialization.

## Reproducibility

The project includes several measures to improve reproducibility:

- Fixed random seeds where applicable.
- Stratified dataset splitting.
- Separate training, validation and testing datasets.
- Explicit dependency versions.
- Saved evaluation reports.
- Automated testing.
- Historical model integrity checksums.
- Documented training and installation procedures.

The complete local project was also tested in a newly created Windows virtual environment to verify dependency installation and application compatibility.

Exact numerical reproducibility across different operating systems, hardware and library environments is not guaranteed.

## Limitations

- The dataset contains historical transactions collected in 2013.
- The dataset is highly imbalanced.
- Most input features are anonymized PCA components.
- The models have not been validated using independent external banking datasets.
- Both model versions were evaluated on the same previously examined test split.
- Probability calibration may not generalize to changing transaction distributions.
- SHAP explanations are approximate and depend on the selected reference data.
- Demonstration transactions may overlap with model training data.
- The application does not include real-time banking integration or production monitoring.
- The cost analysis uses illustrative values rather than actual financial losses.
- Trained model artifacts and dataset-derived transaction files are not distributed with this repository.
- The project is intended for educational, research and portfolio purposes rather than production fraud prevention.

## Future Improvements

Potential future improvements include:

- Independent external dataset validation.
- Temporal validation using more recent transactions.
- Automated cost-sensitive threshold optimization.
- Data drift and concept drift detection.
- Real-time transaction screening through an API.
- FastAPI-based model serving.
- Docker-based deployment.
- Model versioning and experiment tracking.
- Production-oriented monitoring and alerting.
- Secure authentication and role-based access.
- Evaluation of additional probability calibration techniques.

## Dataset Attribution and Licensing

The dataset is provided by the Machine Learning Group at Université Libre de Bruxelles (ULB) in collaboration with Worldline.

The original dataset is not included in this repository.

Users should obtain the dataset from its original distribution page and comply with the applicable dataset license and usage conditions.

Additional information regarding dataset attribution and licensing is available in:

```text
DATA_LICENSE.md
```

### Reference

Dal Pozzolo, A., Caelen, O., Johnson, R. A., and Bontempi, G. (2015). Calibrating Probability with Undersampling for Unbalanced Classification. IEEE Symposium Series on Computational Intelligence.

## Disclaimer

FraudGuard AI is a machine learning portfolio project developed for educational and research purposes.

A transaction marked for review is not necessarily fraudulent, and a transaction that is not flagged is not necessarily legitimate.

The application should not be used as the sole basis for financial decisions, transaction blocking or real-world fraud investigations.

Do not upload sensitive financial information, actual card numbers or personally identifiable information.

## Author

**S.V.Sai Krishna Reddy**

GitHub: https://github.com/Sai7112
