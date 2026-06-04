import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

data_path = Path("Data/Cleaned/transactions_cleaned.csv")
output_folder = Path("Data/Cleaned/analysis_outputs")
chart_folder = Path("Dashboard/Charts")

output_folder.mkdir(parents=True, exist_ok=True)
chart_folder.mkdir(parents=True, exist_ok=True)

transactions = pd.read_csv(data_path)

print("Cleaned data loaded successfully.")
print("Rows:", transactions.shape[0])
print("Columns:", transactions.shape[1])
print()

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

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

metrics = pd.DataFrame({
    "metric": ["accuracy", "precision", "recall", "f1_score"],
    "score": [accuracy, precision, recall, f1]
})

metrics.to_csv(output_folder / "model_metrics.csv", index=False)

print()
print("Model metrics:")
print(metrics)
print()

print("Classification report:")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)

cm_df = pd.DataFrame(
    cm,
    index=["Actual Non-Fraud", "Actual Fraud"],
    columns=["Predicted Non-Fraud", "Predicted Fraud"]
)

cm_df.to_csv(output_folder / "confusion_matrix.csv")

print("Confusion matrix:")
print(cm_df)
print()

plt.figure(figsize=(6, 5))
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.xticks([0, 1], ["Non-Fraud", "Fraud"])
plt.yticks([0, 1], ["Non-Fraud", "Fraud"])

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.tight_layout()
plt.savefig(chart_folder / "confusion_matrix.png", dpi=300)
plt.close()

print("Saved: confusion_matrix.png")

feature_importance = pd.DataFrame({
    "feature": features,
    "importance": model.feature_importances_
}).sort_values("importance", ascending=False)

feature_importance.to_csv(output_folder / "feature_importance.csv", index=False)

plt.figure(figsize=(9, 5))
plt.barh(feature_importance["feature"], feature_importance["importance"])
plt.title("Feature Importance for Fraud Detection Model")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(chart_folder / "feature_importance.png", dpi=300)
plt.close()

print("Saved: feature_importance.png")
print()
print("Model training complete.")