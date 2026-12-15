import pandas as pd

df = pd.read_csv("data/creditcard.csv")

normal = df[df["Class"] == 0].sample(90, random_state=42)
fraud = df[df["Class"] == 1].sample(10, random_state=42)

sample = pd.concat([normal, fraud])
sample = sample.sample(frac=1, random_state=42)

sample.drop(columns=["Class"]).to_csv(
    "sample_transactions.csv", index=False
)

print("Sample dataset created successfully!")