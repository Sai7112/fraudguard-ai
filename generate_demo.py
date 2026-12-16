"""Generate synthetic transactions for application demonstrations."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent

rng = np.random.default_rng(42)

n_transactions = 100

# Generate synthetic PCA-like features
data = {
    f"V{i}": rng.normal(0, 1, n_transactions)
    for i in range(1, 29)
}

# Generate transaction times and amounts
data["Time"] = rng.uniform(0, 172800, n_transactions)

data["Amount"] = rng.lognormal(
    mean=3.5,
    sigma=1.2,
    size=n_transactions
).round(2)

# Introduce unusual feature values for demonstration
indices = rng.choice(
    n_transactions,
    size=10,
    replace=False
)

data["V14"][indices] -= 6
data["V12"][indices] -= 5
data["V10"][indices] -= 4
data["V4"][indices] += 4

# Create the DataFrame
df = pd.DataFrame(data)

# Match the model's expected feature order
features = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount"]
)

df = df[features]

# Save synthetic transactions
output = ROOT / "synthetic_demo.csv"

df.to_csv(output, index=False)

print("Synthetic demonstration data generated.")
print(f"Transactions: {len(df)}")
print(f"Features: {len(df.columns)}")
print(f"Saved to: {output}")
print(df.head())