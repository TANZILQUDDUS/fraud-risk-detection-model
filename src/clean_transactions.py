import pandas as pd
from pathlib import Path

input_path = Path("Data/Raw/transactions.csv")
output_folder = Path("Data/Cleaned")
output_folder.mkdir(parents=True, exist_ok=True)

transactions = pd.read_csv(input_path)

print("Dataset loaded successfully.")
print("Rows:", transactions.shape[0])
print("Columns:", transactions.shape[1])
print()

print("Missing values:")
print(transactions.isnull().sum())
print()

print("Duplicate rows:")
print(transactions.duplicated().sum())
print()

print("Fraud distribution:")
print(transactions["is_fraud"].value_counts())
print()

print("Fraud rate:")
print(round(transactions["is_fraud"].mean(), 4))
print()

transactions = transactions.drop_duplicates()

transactions["amount_category"] = pd.cut(
    transactions["transaction_amount"],
    bins=[0, 25, 100, 500, transactions["transaction_amount"].max()],
    labels=["Low", "Medium", "High", "Very High"],
    include_lowest=True
)

transactions["time_of_day"] = pd.cut(
    transactions["transaction_hour"],
    bins=[-1, 5, 11, 17, 23],
    labels=["Late Night", "Morning", "Afternoon", "Evening"]
)

output_path = output_folder / "transactions_cleaned.csv"
transactions.to_csv(output_path, index=False)

print("Cleaned transaction data saved successfully.")
print(f"Saved to: {output_path}")
print()
print(transactions.head())