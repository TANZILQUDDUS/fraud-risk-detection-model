# Fraud Risk Detection Model

## Overview

This project looks at how transaction data can be used to flag possible fraud. I created a simulated dataset of 50,000 financial transactions and built a machine learning model to predict whether a transaction should be considered high-risk.

The goal was not just to get a high accuracy score, but to understand the tradeoff between catching fraud and creating false alerts.

## Main Question

Can transaction patterns help identify potentially fraudulent activity?

## Tools Used

Python
pandas
numpy
matplotlib
scikit-learn
Random Forest Classifier

## Data

The dataset was generated using Python and includes 50,000 transactions. Each transaction has information such as transaction amount, transaction hour, merchant risk score, whether it was online, whether it was foreign, and distance from the customer’s home.

The fraud rate in the final dataset is about 7.15%, which makes the problem imbalanced. This is useful because fraud detection usually involves far fewer fraud cases than normal transactions.

## Features Used in the Model

The model used these variables:

transaction amount
transaction hour
merchant risk score
customer account age
number of transactions in the last 24 hours
foreign transaction status
online transaction status
distance from home

## What I Did

I first generated the transaction dataset and checked it for missing values and duplicates. Then I created a few extra categories, such as transaction amount category and time of day.

After that, I explored how fraud rates changed across different transaction types. I created charts showing fraud distribution, fraud by amount category, fraud by time of day, fraud by foreign transaction status, and fraud by online transaction status.

Then I trained a Random Forest model to classify transactions as fraud or non-fraud. I evaluated the model using accuracy, precision, recall, F1 score, and a confusion matrix.

## Model Results

At the default threshold, the model produced:

Accuracy: 92.79%
Precision: 49.53%
Recall: 41.05%
F1 Score: 44.89%

The accuracy looks strong, but accuracy is not the most important metric here. Since fraud is rare, a model can still have high accuracy while missing many fraud cases. Recall matters more because it tells us how much fraud the model actually catches.

## Threshold Tuning

I tested different fraud probability thresholds to see how the model changed.

At a 0.30 threshold:

Precision: 34.14%
Recall: 60.29%
F1 Score: 43.59%

Lowering the threshold helped the model catch more fraud, but it also created more false positives. This is the main tradeoff in fraud detection. A bank may be willing to review more flagged transactions if it means missing fewer fraudulent ones.

## Key Takeaway

The project shows why fraud detection is not only a technical problem. It is also a business decision. A stricter model reduces false alarms, but it may miss more fraud. A more aggressive model catches more fraud, but it gives analysts more cases to review.

## Charts Included

Charts are saved in:

```text
Dashboard/Charts