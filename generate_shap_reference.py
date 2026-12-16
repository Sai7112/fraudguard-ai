"""Generate a synthetic background dataset for SHAP demonstrations."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent

# Independent random seed.
rng = np.random.default_rng(123)

# Number of background transactions.
n_transactions = 100

# Generate synthetic PCA-like features.
data = {
    f"V{i}": rng.normal(0, 1, n_transactions)
    for i in range(1, 29)
}

# Generate synthetic transaction times.
data["Time"] = rng.uniform(
    0,
    172800,
    n_transactions
)

# Generate positive transaction amounts.
data["Amount"] = rng.lognormal(
    mean=3.5,
    sigma=1.2,
    size=n_transactions
).round(2)

# Convert generated values into a DataFrame.
df = pd.DataFrame(data)

# Maintain the expected model feature order.
features = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount"]
)

df = df[features]

# Create the output directory if necessary.
output_dir = ROOT / "reports_v3"

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

# Save the synthetic reference dataset.
output = output_dir / "synthetic_shap_reference.csv"

df.to_csv(
    output,
    index=False
)

# Display generation results.
print("=" * 50)
print("Synthetic SHAP reference generated successfully.")
print("=" * 50)

print(f"Transactions: {len(df)}")
print(f"Features: {len(df.columns)}")
print(f"Missing values: {df.isna().sum().sum()}")
print(f"Saved to: {output}")

print("\nFirst five transactions:")
print(df.head())