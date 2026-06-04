import pandas as pd
from pathlib import Path

output_folder = Path("Data/Cleaned/analysis_outputs")

transactions = pd.read_csv("Data/Cleaned/transactions_cleaned.csv")
model_metrics = pd.read_csv(output_folder / "model_metrics.csv")
threshold_results = pd.read_csv(output_folder / "threshold_tuning_results.csv")
feature_importance = pd.read_csv(output_folder / "feature_importance.csv")

summary_lines = []

summary_lines.append("Fraud Risk Detection Model - Final Summary")
summary_lines.append("=" * 50)
summary_lines.append("")
summary_lines.append(f"Total transactions analyzed: {transactions.shape[0]:,}")
summary_lines.append(f"Fraudulent transactions: {transactions['is_fraud'].sum():,}")
summary_lines.append(f"Fraud rate: {transactions['is_fraud'].mean():.2%}")
summary_lines.append("")

summary_lines.append("Default Model Metrics")
summary_lines.append("-" * 50)

for _, row in model_metrics.iterrows():
    summary_lines.append(f"{row['metric']}: {row['score']:.2%}")

summary_lines.append("")
summary_lines.append("Threshold Tuning Results")
summary_lines.append("-" * 50)

for _, row in threshold_results.iterrows():
    summary_lines.append(
        f"Threshold {row['threshold']:.2f}: "
        f"Precision {row['precision']:.2%}, "
        f"Recall {row['recall']:.2%}, "
        f"F1 {row['f1_score']:.2%}"
    )

summary_lines.append("")
summary_lines.append("Most Important Model Features")
summary_lines.append("-" * 50)

for _, row in feature_importance.head(5).iterrows():
    summary_lines.append(f"{row['feature']}: {row['importance']:.4f}")

summary_lines.append("")
summary_lines.append("Business Interpretation")
summary_lines.append("-" * 50)
summary_lines.append(
    "The model shows that fraud detection requires balancing precision and recall. "
    "Using the default threshold produces fewer false positives, but misses more fraudulent transactions. "
    "Lowering the threshold to 0.30 increases fraud recall, meaning the model catches more high-risk transactions, "
    "but also creates more false alerts. In a financial services setting, this tradeoff may be acceptable when the cost "
    "of missing fraud is higher than the cost of reviewing extra flagged transactions."
)

summary_text = "\n".join(summary_lines)

output_path = output_folder / "final_project_summary.txt"

with open(output_path, "w") as file:
    file.write(summary_text)

print(summary_text)
print()
print(f"Final summary saved to: {output_path}")