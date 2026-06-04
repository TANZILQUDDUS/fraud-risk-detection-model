import pandas as pd
import numpy as np
from pathlib import Path

np.random.seed(42)

n_transactions = 50000

transaction_ids = range(1, n_transactions + 1)

customer_ids = np.random.randint(10000, 20000, n_transactions)

transaction_amount = np.random.exponential(scale=75, size=n_transactions).round(2)

transaction_hour = np.random.randint(0, 24, n_transactions)

merchant_risk_score = np.random.beta(a=2, b=5, size=n_transactions).round(3)

customer_age_days = np.random.randint(30, 3650, n_transactions)

num_transactions_last_24h = np.random.poisson(lam=2, size=n_transactions)

is_foreign_transaction = np.random.choice([0, 1], size=n_transactions, p=[0.88, 0.12])

is_online_transaction = np.random.choice([0, 1], size=n_transactions, p=[0.55, 0.45])

distance_from_home_km = np.random.exponential(scale=40, size=n_transactions).round(2)

risk_score = (
    0.025 * transaction_amount
    + 3.5 * merchant_risk_score
    + 0.35 * num_transactions_last_24h
    + 1.5 * is_foreign_transaction
    + 1.0 * is_online_transaction
    + 0.015 * distance_from_home_km
)

risk_score += np.random.normal(0, 2, n_transactions)

fraud_probability = 1 / (1 + np.exp(-(risk_score - 10)))

is_fraud = np.random.binomial(1, fraud_probability)

transactions = pd.DataFrame({
    "transaction_id": transaction_ids,
    "customer_id": customer_ids,
    "transaction_amount": transaction_amount,
    "transaction_hour": transaction_hour,
    "merchant_risk_score": merchant_risk_score,
    "customer_age_days": customer_age_days,
    "num_transactions_last_24h": num_transactions_last_24h,
    "is_foreign_transaction": is_foreign_transaction,
    "is_online_transaction": is_online_transaction,
    "distance_from_home_km": distance_from_home_km,
    "is_fraud": is_fraud
})

output_folder = Path("Data/Raw")
output_folder.mkdir(parents=True, exist_ok=True)

output_path = output_folder / "transactions.csv"
transactions.to_csv(output_path, index=False)

print("Transaction dataset created successfully.")
print(f"Saved to: {output_path}")
print("Rows:", transactions.shape[0])
print("Columns:", transactions.shape[1])
print()
print("Fraud distribution:")
print(transactions["is_fraud"].value_counts())
print()
print("Fraud rate:")
print(transactions["is_fraud"].mean())
print()
print(transactions.head())