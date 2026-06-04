import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

data_path = Path("Data/Cleaned/transactions_cleaned.csv")
chart_folder = Path("Dashboard/Charts")
output_folder = Path("Data/Cleaned/analysis_outputs")

chart_folder.mkdir(parents=True, exist_ok=True)
output_folder.mkdir(parents=True, exist_ok=True)

transactions = pd.read_csv(data_path)

print("Cleaned data loaded successfully.")
print("Rows:", transactions.shape[0])
print("Columns:", transactions.shape[1])
print()

fraud_counts = transactions["is_fraud"].value_counts().reset_index()
fraud_counts.columns = ["is_fraud", "count"]
fraud_counts.to_csv(output_folder / "fraud_distribution.csv", index=False)

plt.figure(figsize=(7, 5))
plt.bar(fraud_counts["is_fraud"].astype(str), fraud_counts["count"])
plt.title("Fraud vs Non-Fraud Transactions")
plt.xlabel("Is Fraud")
plt.ylabel("Transaction Count")
plt.tight_layout()
plt.savefig(chart_folder / "fraud_distribution.png", dpi=300)
plt.close()

print("Saved: fraud_distribution.png")

fraud_by_amount = (
    transactions
    .groupby("amount_category", observed=True)["is_fraud"]
    .mean()
    .reset_index(name="fraud_rate")
)

fraud_by_amount.to_csv(output_folder / "fraud_rate_by_amount_category.csv", index=False)

plt.figure(figsize=(8, 5))
plt.bar(fraud_by_amount["amount_category"].astype(str), fraud_by_amount["fraud_rate"])
plt.title("Fraud Rate by Transaction Amount Category")
plt.xlabel("Amount Category")
plt.ylabel("Fraud Rate")
plt.tight_layout()
plt.savefig(chart_folder / "fraud_rate_by_amount_category.png", dpi=300)
plt.close()

print("Saved: fraud_rate_by_amount_category.png")

fraud_by_time = (
    transactions
    .groupby("time_of_day", observed=True)["is_fraud"]
    .mean()
    .reset_index(name="fraud_rate")
)

fraud_by_time.to_csv(output_folder / "fraud_rate_by_time_of_day.csv", index=False)

plt.figure(figsize=(8, 5))
plt.bar(fraud_by_time["time_of_day"].astype(str), fraud_by_time["fraud_rate"])
plt.title("Fraud Rate by Time of Day")
plt.xlabel("Time of Day")
plt.ylabel("Fraud Rate")
plt.tight_layout()
plt.savefig(chart_folder / "fraud_rate_by_time_of_day.png", dpi=300)
plt.close()

print("Saved: fraud_rate_by_time_of_day.png")

foreign_summary = (
    transactions
    .groupby("is_foreign_transaction")["is_fraud"]
    .mean()
    .reset_index(name="fraud_rate")
)

foreign_summary.to_csv(output_folder / "fraud_rate_by_foreign_transaction.csv", index=False)

plt.figure(figsize=(7, 5))
plt.bar(foreign_summary["is_foreign_transaction"].astype(str), foreign_summary["fraud_rate"])
plt.title("Fraud Rate by Foreign Transaction Status")
plt.xlabel("Foreign Transaction")
plt.ylabel("Fraud Rate")
plt.tight_layout()
plt.savefig(chart_folder / "fraud_rate_by_foreign_transaction.png", dpi=300)
plt.close()

print("Saved: fraud_rate_by_foreign_transaction.png")

online_summary = (
    transactions
    .groupby("is_online_transaction")["is_fraud"]
    .mean()
    .reset_index(name="fraud_rate")
)

online_summary.to_csv(output_folder / "fraud_rate_by_online_transaction.csv", index=False)

plt.figure(figsize=(7, 5))
plt.bar(online_summary["is_online_transaction"].astype(str), online_summary["fraud_rate"])
plt.title("Fraud Rate by Online Transaction Status")
plt.xlabel("Online Transaction")
plt.ylabel("Fraud Rate")
plt.tight_layout()
plt.savefig(chart_folder / "fraud_rate_by_online_transaction.png", dpi=300)
plt.close()

print("Saved: fraud_rate_by_online_transaction.png")

print()
print("EDA complete. Charts and summary tables saved.")
print(f"Charts saved to: {chart_folder}")
print(f"Tables saved to: {output_folder}")