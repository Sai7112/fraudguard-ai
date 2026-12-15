from pathlib import Path
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, roc_auc_score

# Load the existing trained model
bundle = joblib.load("models/fraud.joblib")

model = bundle["model"]
features = bundle["features"]

# Load and clean the original dataset
df = pd.read_csv("data/creditcard.csv").drop_duplicates()

X = df[features]
y = df["Class"]

# Recreate the original test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# Generate fraud scores
scores = model.predict_proba(X_test)[:, 1]

# Calculate ROC curve and AUC
fpr, tpr, thresholds = roc_curve(y_test, scores)
auc = roc_auc_score(y_test, scores)

# Verify against the original evaluation report
metrics = json.loads(
    Path("reports/test_metrics.json").read_text()
)

original_auc = metrics["test_roc_auc"]

if abs(auc - original_auc) > 0.000001:
    raise ValueError("AUC mismatch. Check the original dataset and model.")

# Create the ROC curve
plt.figure(figsize=(8, 5))

plt.plot(
    fpr,
    tpr,
    color="royalblue",
    linewidth=2,
    label=f"Soft Voting (AUC = {auc:.4f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Random classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - V2 Baseline Model")
plt.legend(loc="lower right")
plt.grid(alpha=0.2)
plt.tight_layout()

# Save the generated image
Path("reports").mkdir(exist_ok=True)

plt.savefig("reports/roc_curve.png", dpi=200)
plt.close()

print(f"Test transactions: {len(X_test)}")
print(f"Original ROC-AUC: {original_auc:.8f}")
print(f"Calculated ROC-AUC: {auc:.8f}")
print("ROC curve generated successfully!")
print("Saved to reports/roc_curve.png")