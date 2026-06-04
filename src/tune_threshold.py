import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

data_path = Path("Data/Cleaned/transactions_cleaned.csv")
output_folder = Path("Data/Cleaned/analysis_outputs")
chart_folder = Path("Dashboard/Charts")

output_folder.mkdir(parents=True, exist_ok=True)
chart_folder.mkdir(parents=True, exist_ok=True)

transactions = pd.read_csv(data_path)

features = [
    "transaction_amount",
    "transaction_hour",
    "merchant_risk_score",
    "customer_age_days",
    "num_transactions_last_24h",
    "is_foreign_transaction",
    "is_online_transaction",
    "distance_from_home_km"
]

X = transactions[features]
y = transactions["is_fraud"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

print("Training model...")
model.fit(X_train, y_train)

fraud_probabilities = model.predict_proba(X_test)[:, 1]

thresholds = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]

results = []

for threshold in thresholds:
    y_pred_threshold = (fraud_probabilities >= threshold).astype(int)

    precision = precision_score(y_test, y_pred_threshold)
    recall = recall_score(y_test, y_pred_threshold)
    f1 = f1_score(y_test, y_pred_threshold)

    results.append({
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    })

threshold_results = pd.DataFrame(results)
threshold_results.to_csv(output_folder / "threshold_tuning_results.csv", index=False)

print()
print("Threshold tuning results:")
print(threshold_results)

plt.figure(figsize=(8, 5))
plt.plot(threshold_results["threshold"], threshold_results["precision"], marker="o", label="Precision")
plt.plot(threshold_results["threshold"], threshold_results["recall"], marker="o", label="Recall")
plt.plot(threshold_results["threshold"], threshold_results["f1_score"], marker="o", label="F1 Score")
plt.title("Fraud Model Threshold Tuning")
plt.xlabel("Fraud Probability Threshold")
plt.ylabel("Score")
plt.legend()
plt.tight_layout()
plt.savefig(chart_folder / "threshold_tuning.png", dpi=300)
plt.close()

print()
print("Saved: threshold_tuning.png")

chosen_threshold = 0.30
y_pred_chosen = (fraud_probabilities >= chosen_threshold).astype(int)

cm = confusion_matrix(y_test, y_pred_chosen)

cm_df = pd.DataFrame(
    cm,
    index=["Actual Non-Fraud", "Actual Fraud"],
    columns=["Predicted Non-Fraud", "Predicted Fraud"]
)

cm_df.to_csv(output_folder / "confusion_matrix_threshold_030.csv")

print()
print("Confusion matrix at threshold 0.30:")
print(cm_df)

plt.figure(figsize=(6, 5))
plt.imshow(cm)
plt.title("Confusion Matrix at 0.30 Threshold")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.xticks([0, 1], ["Non-Fraud", "Fraud"])
plt.yticks([0, 1], ["Non-Fraud", "Fraud"])

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.tight_layout()
plt.savefig(chart_folder / "confusion_matrix_threshold_030.png", dpi=300)
plt.close()

print("Saved: confusion_matrix_threshold_030.png")
print()
print("Threshold tuning complete.")